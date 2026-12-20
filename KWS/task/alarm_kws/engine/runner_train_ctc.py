"""训练流式 CTC 声韵母模型（关键词无关，供任意关键词解码复用）。

参数全部来自 config/train.yaml（load_config 读取），训练逻辑与原 runner_ctc.py 一致。
"""
import os
import random
import time

import numpy as np
import torch
import torchaudio

from KWS.task.alarm_kws.config import (
    AUDIO,
    CKPT_BY_ARCH,
    CMVN_PATH,
    FEATURE_DIR,
    MODEL_VARIANTS,
    RUN_DIR,
    TRAIN,
    VOCAB_PATH,
    load_config,
)
from KWS.task.alarm_kws.dataset.data import (
    BucketSampler,
    FeatureDataset,
    collate_batch,
    load_cmvn,
    load_noise_bank,
    read_durations,
)
from KWS.net.ctc.model import CTCNet
from KWS.task.alarm_kws.label import load_vocab

# 大模型显存占用更高，按架构调整批大小与单批帧数上限
ARCH_TRAIN = {
    "small": {"batch_size": 96, "max_frames": 36000},
    "small_cdc": {"batch_size": 96, "max_frames": 36000},
    # Transducer 的联合后验是 [B, T, U+1, V] 的 4 维张量，需压低批内帧数防显存溢出
    "small_rnnt": {"batch_size": 24, "max_frames": 10000},
    "small_rnnt_frozen": {"batch_size": 24, "max_frames": 10000},
    "mid": {"batch_size": 96, "max_frames": 36000},
    "big": {"batch_size": 40, "max_frames": 16000},
    "large": {"batch_size": 96, "max_frames": 36000},
}


class RunnerTrainCtc:
    """流式 CTC 模型的训练/验证/保存主循环，参数由 train.yaml 提供。"""

    def __init__(self, config):
        self.config = config
        config = config or {}
        self.arch = config.get("arch") or "small"
        self.epochs = int(config.get("epochs") or TRAIN["epochs"])
        self.lr = float(config.get("lr") or 0.0)
        self.clip = float(config.get("clip") or 0.0)
        self.init = config.get("init") or ""
        self.resume = bool(config.get("resume", False))
        self.limit_utts = int(config.get("limit_utts") or 0)
        self.no_amp = bool(config.get("no_amp", False))
        self.aux_weight = float(config.get("aux_weight") or 0.0)
        self.rnnt_weight = float(config.get("rnnt_weight") or 0.0)
        self.freeze_encoder = bool(config.get("freeze_encoder", False))
        self.ckpt_out = config.get("ckpt_out") or ""
        self.no_extra = bool(config.get("no_extra", False))

    def _apply_assets(self):
        """准备词表、CMVN 与噪声 mel 库。"""
        vocab = load_vocab(VOCAB_PATH)
        cmvn = load_cmvn(CMVN_PATH)
        noise_bank = load_noise_bank()
        print("[assets] units=%d cmvn=%s noise=%s"
              % (len(vocab), cmvn is not None,
                 "None" if noise_bank is None else "%d帧" % noise_bank.shape[0]))
        return vocab, cmvn, noise_bank

    def _apply_limit(self, records, limit):
        """等间隔抽样取 limit 条(直接取开头会引入 split 内的分布偏差)。"""
        if not limit or limit >= len(records):
            return records
        stride = len(records) / float(limit)
        return [records[int(index * stride)] for index in range(limit)]

    def _apply_loader(self, split, cmvn, noise_bank, train=True, limit=0, extra=True):
        """构造 dataset + 桶采样 + dataloader；训练时并入补充正样本 split。"""
        dataset = FeatureDataset(split, cmvn=cmvn, train=train, noise_bank=noise_bank)
        dataset.records = self._apply_limit(dataset.records, limit)
        durations = read_durations(split, dataset.records)
        datasets = [dataset]
        extra_ready = (
            extra and train
            and os.path.exists(os.path.join(FEATURE_DIR, "extra_pos", "index.jsonl"))
        )
        if extra_ready:
            extra_set = FeatureDataset("extra_pos", cmvn=cmvn, train=train, noise_bank=noise_bank)
            datasets.append(extra_set)
            durations += read_durations("extra_pos", extra_set.records)
            print("[data] 并入补充正样本 %d 条" % len(extra_set), flush=True)
        combined = datasets[0] if len(datasets) == 1 else torch.utils.data.ConcatDataset(datasets)
        sampler = BucketSampler(durations, TRAIN["batch_size"], shuffle=train,
                                max_frames=TRAIN["max_frames"])
        workers = TRAIN["num_workers"] if train else max(2, TRAIN["num_workers"] // 2)
        loader = torch.utils.data.DataLoader(
            combined,
            batch_sampler=sampler,
            collate_fn=collate_batch,
            num_workers=workers,
            pin_memory=True,
            persistent_workers=workers > 0,
            prefetch_factor=TRAIN["prefetch_factor"] if workers > 0 else None,
        )
        return loader

    def _apply_loaders(self, cmvn, noise_bank):
        """构造训练/验证 dataloader（验证集按训练集规模 1/10 抽样）。"""
        train_loader = self._apply_loader("train", cmvn, noise_bank, train=True,
                                          limit=self.limit_utts, extra=not self.no_extra)
        dev_ready = os.path.exists(os.path.join(FEATURE_DIR, "dev", "index.jsonl"))
        dev_limit = max(1, self.limit_utts // 10) if self.limit_utts else 0
        dev_loader = (
            self._apply_loader("dev", cmvn, None, train=False, limit=dev_limit) if dev_ready else None
        )
        return train_loader, dev_loader

    def _apply_optimizer(self, model):
        """AdamW + 线性 warmup + cosine 衰减。"""
        return torch.optim.AdamW(
            model.parameters(), lr=TRAIN["lr"], weight_decay=TRAIN["weight_decay"]
        )

    def _lr_lambda(self, step):
        """warmup 后余弦退火到 0.1 倍学习率。"""
        warmup = TRAIN["warmup_steps"]
        if step < warmup:
            return (step + 1) / warmup
        progress = min(1.0, (step - warmup) / 40000.0)
        return 0.1 + 0.9 * 0.5 * (1.0 + np.cos(np.pi * progress))

    def _apply_eval(self, model, loader, device):
        """验证集 CTC loss。"""
        model.eval()
        criterion = torch.nn.CTCLoss(blank=0, zero_infinity=True)
        total_loss, total_frames = 0.0, 0.0
        with torch.no_grad():
            for mel, lengths, labels, target_lengths in loader:
                try:
                    mel = mel.to(device)
                    logits = model(mel)
                    out_lengths = model.logits_lengths(lengths)
                    loss = criterion(
                        logits.log_softmax(dim=-1).transpose(0, 1),
                        labels.to(device),
                        out_lengths,
                        target_lengths,
                    )
                except torch.cuda.OutOfMemoryError:
                    torch.cuda.empty_cache()
                    continue
                total_loss += float(loss) * float(lengths.sum())
                total_frames += float(lengths.sum())
        model.train()
        return total_loss / max(1.0, total_frames)

    def _apply_resume(self, model, optimizer, ckpt_path):
        """从 best ckpt 续训，返回 (起始 epoch, 已走步数, 历史最优 loss)。"""
        if not os.path.exists(ckpt_path):
            print("[resume] 未找到 %s，从头训练" % ckpt_path)
            return 0, 0, float("inf")
        state = torch.load(ckpt_path, map_location="cpu")
        try:
            model.load_state_dict(state["model"])
        except RuntimeError:
            # 结构差异(如新增辅助头)时退化为宽松加载
            model.load_state_dict(state["model"], strict=False)
        if "optimizer" in state:
            optimizer.load_state_dict(state["optimizer"])
        start_epoch = int(state.get("epoch", 0)) + 1
        global_step = int(state.get("global_step", 0))
        best_loss = float(state.get("best_loss", float("inf")))
        print("[resume] 从 epoch%d 续训 (step=%d, best_loss=%.4f)"
              % (start_epoch, global_step, best_loss), flush=True)
        return start_epoch, global_step, best_loss

    def _apply_init(self, model, ckpt_path):
        """用已有 ckpt 热启动；结构不一致的键(例如新增辅助头)跳过。"""
        if not os.path.exists(ckpt_path):
            print("[init] 未找到 %s，跳过" % ckpt_path, flush=True)
            return
        state = torch.load(ckpt_path, map_location="cpu")
        missing, unexpected = model.load_state_dict(state["model"], strict=False)
        print("[init] 热启动 %s (缺失 %d 键, 多余 %d 键)"
              % (os.path.basename(ckpt_path), len(missing), len(unexpected)), flush=True)

    def _pad_targets(self, labels, target_lengths):
        """扁平标签 [sum(U)] -> 右补 blank(0) 的 [B, U_max]，供 rnnt_loss 使用。"""
        rows = int(target_lengths.numel())
        width = max(1, int(target_lengths.max().item()) if rows else 1)
        padded = labels.new_zeros((rows, width))
        offset = 0
        for row, length in enumerate(target_lengths.tolist()):
            padded[row, :length] = labels[offset : offset + length]
            offset += length
        return padded

    def _apply_freeze(self, model):
        """冻结 CTC 主干，只训练 Transducer 分支(隔离 CTC 头漂移的对照实验)。"""
        for name, parameter in model.named_parameters():
            parameter.requires_grad = name.startswith("rnnt.")
        trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
        print("[freeze] 只训练 Transducer 分支 (可训参数 %.1f K)" % (trainable / 1000.0), flush=True)

    def _apply_freeze_bn(self, model):
        """冻结主干时 BN 保持推理模式，避免 running stats 被训练数据改写。"""
        for module in model.modules():
            if isinstance(module, torch.nn.modules.batchnorm._BatchNorm):
                module.eval()

    def _apply_step(self, model, optimizer, scheduler, scaler, criterion, device, batch,
                    aux_weight=0.0, rnnt_weight=0.0):
        """单批前向/反向/更新，返回 (loss, 帧数)；显存不足时返回 None 跳过该批。"""
        mel, lengths, labels, target_lengths = batch
        use_amp = device.type == "cuda" and TRAIN["amp"]
        use_rnnt = rnnt_weight > 0 and getattr(model, "rnnt", None) is not None
        targets = self._pad_targets(labels, target_lengths) if use_rnnt else None
        try:
            mel = mel.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)
            target_lengths = target_lengths.to(device, non_blocking=True)
            with torch.cuda.amp.autocast(enabled=use_amp):
                logits, aux_logits, hidden = model(mel, with_aux=True, with_hidden=True)
            log_probs = logits.log_softmax(dim=-1).float().transpose(0, 1)
            out_lengths = model.logits_lengths(lengths)
            loss = criterion(log_probs, labels, out_lengths, target_lengths)
            if aux_logits is not None and aux_weight > 0:
                aux_probs = aux_logits.log_softmax(dim=-1).float().transpose(0, 1)
                loss = loss + aux_weight * criterion(aux_probs, labels, out_lengths, target_lengths)
            if use_rnnt:
                targets = targets.to(device, non_blocking=True)
                joint = model.rnnt.joint_logits(hidden, targets)
                loss = loss + rnnt_weight * torchaudio.functional.rnnt_loss(
                    joint, targets.to(torch.int32), out_lengths.to(device).int(), target_lengths.int(),
                    blank=0, reduction="mean", fused_log_softmax=True,
                )
            optimizer.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), TRAIN["grad_clip"])
            scaler.step(optimizer)
            scaler.update()
            scheduler.step()
            return float(loss), float(lengths.sum())
        except torch.cuda.OutOfMemoryError:
            optimizer.zero_grad(set_to_none=True)
            torch.cuda.empty_cache()
            print("[oom] 跳过该批 (%d 帧)" % int(lengths.sum()), flush=True)
            return None

    def _apply_epoch(self, epoch, model, train_loader, optimizer, scheduler, scaler, criterion,
                     device, global_step):
        """跑完一个 epoch 的训练批，返回更新后的 global_step。"""
        model.train()
        if self.freeze_encoder:
            self._apply_freeze_bn(model)
        running_loss, running_frames = 0.0, 0.0
        for batch in train_loader:
            stepped = self._apply_step(model, optimizer, scheduler, scaler, criterion, device, batch,
                                       aux_weight=self.aux_weight, rnnt_weight=self.rnnt_weight)
            if stepped is None:
                continue
            loss, frames = stepped
            global_step += 1
            running_loss += loss * frames
            running_frames += frames
            if global_step % 100 == 0:
                print("[train] ep%d step%d loss=%.4f lr=%.2e"
                      % (epoch, global_step, running_loss / running_frames,
                         scheduler.get_last_lr()[0]), flush=True)
                running_loss, running_frames = 0.0, 0.0
        return global_step

    def _apply_save(self, model, optimizer, ckpt_path, epoch, global_step, best_loss, vocab_size):
        """保存 ckpt（含优化器状态与训练进度，便于续训）。"""
        torch.save(
            {
                "model": model.state_dict(),
                "optimizer": optimizer.state_dict(),
                "epoch": epoch,
                "global_step": global_step,
                "best_loss": best_loss,
                "arch": self.arch,
                "vocab_size": vocab_size,
            },
            ckpt_path,
        )
        print("[ckpt] 保存 %s (dev_loss=%.4f)" % (ckpt_path, best_loss), flush=True)

    def _apply_scheduler(self, optimizer, global_step, device):
        """学习率调度 + CTC 准则 + 梯度缩放器，并打印本次训练超参。"""
        scheduler = torch.optim.lr_scheduler.LambdaLR(
            optimizer, self._lr_lambda, last_epoch=global_step - 1
        )
        criterion = torch.nn.CTCLoss(blank=0, zero_infinity=True)
        scaler = torch.cuda.amp.GradScaler(enabled=device.type == "cuda" and TRAIN["amp"])
        print("[train] arch=%s amp=%s batch=%d max_frames=%d aux_weight=%.2f rnnt_weight=%.2f"
              % (self.arch, TRAIN["amp"], TRAIN["batch_size"], TRAIN["max_frames"],
                 self.aux_weight, self.rnnt_weight), flush=True)
        return scheduler, criterion, scaler

    def _apply_train(self):
        """主训练循环：混合精度 + CTC + 定期验证/保存最佳模型。"""
        os.makedirs(RUN_DIR, exist_ok=True)
        torch.manual_seed(TRAIN["seed"])
        random.seed(TRAIN["seed"])
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        TRAIN.update(ARCH_TRAIN[self.arch])
        ckpt_path = self.ckpt_out or CKPT_BY_ARCH[self.arch]

        vocab, cmvn, noise_bank = self._apply_assets()
        train_loader, dev_loader = self._apply_loaders(cmvn, noise_bank)

        model = CTCNet(AUDIO["n_mels"], len(vocab), MODEL_VARIANTS[self.arch]).to(device)
        param_count = sum(parameter.numel() for parameter in model.parameters())
        print("[model] arch=%s 参数量 %.1f K" % (self.arch, param_count / 1000.0), flush=True)
        if self.init:
            self._apply_init(model, self.init)
        if self.freeze_encoder:
            self._apply_freeze(model)

        optimizer = self._apply_optimizer(model)
        start_epoch, global_step, best_loss = (
            self._apply_resume(model, optimizer, ckpt_path) if self.resume
            else (0, 0, float("inf"))
        )
        if global_step:
            for group in optimizer.param_groups:
                group["lr"] = TRAIN["lr"]
                group["initial_lr"] = TRAIN["lr"]
        scheduler, criterion, scaler = self._apply_scheduler(optimizer, global_step, device)

        for epoch in range(start_epoch, self.epochs):
            started = time.time()
            global_step = self._apply_epoch(epoch, model, train_loader, optimizer, scheduler,
                                            scaler, criterion, device, global_step)
            dev_loss = self._apply_eval(model, dev_loader, device) if dev_loader else float("nan")
            elapsed = (time.time() - started) / 60.0
            print("[epoch] %d dev_loss=%.4f 用时 %.1f 分钟" % (epoch, dev_loss, elapsed), flush=True)
            if np.isnan(dev_loss):
                dev_loss = 0.0 if best_loss == float("inf") else best_loss + 1.0
            if dev_loss < best_loss or self.freeze_encoder:
                # 冻结主干时 CTC dev 不变，按最后一个 epoch 保存
                best_loss = dev_loss
                self._apply_save(model, optimizer, ckpt_path, epoch, global_step, best_loss,
                                 len(vocab))

    def run(self):
        """按 YAML 参数训练：先覆盖 TRAIN 里的可选超参，再跑主循环。"""
        if self.no_amp:
            TRAIN["amp"] = False
        if self.lr:
            TRAIN["lr"] = self.lr
        if self.clip:
            TRAIN["grad_clip"] = self.clip
        self._apply_train()


def main():
    RunnerTrainCtc(load_config("train")).run()


if __name__ == "__main__":
    main()
