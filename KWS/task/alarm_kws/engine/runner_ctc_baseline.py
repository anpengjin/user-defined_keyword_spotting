"""CTC 基线（small/mid/big/large）：训练 + 推理合在一个 Runner 里。

train 段沿用原 train.yaml 的参数，跑原 runner_train_ctc.py 的训练循环；
infer 段在同一 ckpt 上按 decoders 列表逐个解码器评估召回/误唤醒：
  filler - 本项目关键词-填充 Viterbi 解码（原 runner_eval_far.py）
  fsd    - KWStreamingSearch 的 CTC-FSD 解码（原 runner_eval_decoder.py）
两种解码器共用同一套 mel 域远场仿真、峰值收集与 FA24 阈值标定流程，只是打分器不同。

参数统一来自 config/kws_ctc_baseline.yaml（load_config 读取）：
    python -m KWS.task.alarm_kws.engine.runner_ctc_baseline train|infer
"""
import json
import os
import random
import sys
import time

import numpy as np
import torch
import torchaudio

from KWS.task.alarm_kws.config import (
    AUDIO,
    CKPT_BY_ARCH,
    CKPT_PATH,
    CMVN_PATH,
    FEATURE_DIR,
    KEYWORDS,
    MODEL_VARIANTS,
    PROJECT_ROOT,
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
    load_index,
    load_noise_bank,
    normalize,
    read_durations,
    read_item_mel,
)
from KWS.task.alarm_kws.label import keyword_to_units, load_vocab, units_to_ids
from KWS.task.alarm_kws.search.decode_keyword import KeywordBank, pick_peaks
from KWS.task.alarm_kws.search.kws_stream_search import StreamSearchBank
from KWS.net.ctc.model import CTCNet

BLOCK_FRAMES = 60000  # 约 10 分钟一个块，控制内存与 Viterbi 长度
MIN_GAP_FRAMES = 50   # 同一关键词 0.5 秒内只算一次触发
PEAK_THRESHOLD = -1.0 # 峰值收集下界(置信度约在 -0.5~0)，远低于工作点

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


class RunnerCtcBaseline:
    """CTC 基线（small/mid/big/large）：训练 + 推理（filler / CTC-FSD 两种解码）合在一个类里。"""

    def __init__(self, config):
        self.config = config or {}
        self.train_cfg = dict(self.config.get("train") or {})
        self.infer_cfg = dict(self.config.get("infer") or {})
        self._apply_train_defaults()   # 子类覆盖：强制 arch / 损失权重

    def _apply_train_defaults(self):
        """子类可覆盖：合并前的默认训练配置（基线不需要改任何东西）。"""

    def _apply_train_args(self):
        """把 train 段的键取成属性（键名与原 argparse 的 dest 一一对应）。"""
        config = self.train_cfg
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

    def train(self):
        """按 train 段参数训练：先解析 YAML，再覆盖 TRAIN 里的可选超参，最后跑主循环。"""
        self._apply_train_args()
        if self.no_amp:
            TRAIN["amp"] = False
        if self.lr:
            TRAIN["lr"] = self.lr
        if self.clip:
            TRAIN["grad_clip"] = self.clip
        self._apply_train()

    # --- 以下为推理侧（原 runner_eval_far.py 的收集/标定/报告 + 原 runner_eval_decoder.py 的 CTC-FSD）---

    def _apply_infer_args(self):
        """把 infer 段的键取成属性（键名与原 argparse 的 dest 一一对应）。"""
        config = self.infer_cfg
        self.ckpt = config.get("ckpt") or CKPT_PATH
        self.neg_limit = int(config.get("neg_limit") or 0)
        self.pos_limit = int(config.get("pos_limit") or 0)
        self.targets = [float(value) for value in config.get("targets") or [5]]
        self.seed = int(config.get("seed") or 2026)
        self.stage2 = bool(config.get("stage2", False))
        self.decoders = list(config.get("decoders") or ["filler"])
        self.bonus = float(config.get("bonus") or 3.5)

    @staticmethod
    def _decoder_bank(name, keyword_ids, bonus):
        """解码器工厂：filler=本项目关键词-填充解码；fsd=KWStreamingSearch CTC-FSD。"""
        if name == "filler":
            return KeywordBank(keyword_ids)
        if name == "fsd":
            return StreamSearchBank(keyword_ids, bonus=bonus)
        raise SystemExit("未知解码器: %s（可选 filler / fsd）" % name)

    @staticmethod
    def _apply_stage2(stage2, device, mel, peaks, keyword_index):
        """二阶段校验：只保留分类器判为该关键词的候选点。"""
        if stage2 is None or peaks.size == 0:
            return peaks
        from KWS.task.alarm_kws.search.stage2 import _apply_window, score_windows

        windows = [_apply_window(mel, int(frame), rng=None) for frame in peaks]
        probs = score_windows(stage2, device, windows)
        accepted = (probs.argmax(axis=1) == keyword_index)
        return peaks[accepted]

    @staticmethod
    def _apply_stage2_scores(stage2, device, mel, confidence, best):
        """正样本：逐关键词取最高置信度那一帧，若二阶段判为其他类则判负。"""
        from KWS.task.alarm_kws.search.stage2 import _apply_window, score_windows

        peaks = confidence.argmax(axis=1)
        windows = [_apply_window(mel, int(frame), rng=None) for frame in peaks]
        probs = score_windows(stage2, device, windows)
        keep = probs.argmax(axis=1) == np.arange(len(KEYWORDS))
        return np.where(keep, best, -1e9).astype(np.float32)

    @staticmethod
    def _apply_model(ckpt_path):
        """载入声学模型；结构由 ckpt 中的 arch 字段决定。"""
        vocab = load_vocab(VOCAB_PATH)
        state = torch.load(ckpt_path, map_location="cpu")
        arch = state.get("arch", "small")
        model = CTCNet(AUDIO["n_mels"], len(vocab), MODEL_VARIANTS[arch])
        model.load_state_dict(state["model"])
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        model.to(device).eval()
        print("[model] %s (arch=%s, dev_loss=%.4f)"
              % (os.path.basename(ckpt_path), arch, state.get("best_loss", float("nan"))), flush=True)
        return model, vocab, device

    @staticmethod
    def _simulate_mel(mel, rng, noise_bank):
        """mel 域远场仿真：加噪 + 时间平滑(混响近似) + 随机增益。"""
        if noise_bank is not None and rng.random() < 0.7:
            start = rng.randint(0, max(0, noise_bank.shape[0] - mel.shape[0]))
            noise = noise_bank[start : start + mel.shape[0]]
            if noise.shape[0] == mel.shape[0]:
                gain = float(mel.mean() - rng.uniform(5.0, 15.0) - noise.mean())
                mel = np.logaddexp(mel, noise + gain)
        if rng.random() < 0.5:
            mel = 0.65 * mel + 0.35 * RunnerCtcBaseline._smooth(mel, 3)
        mel = mel + rng.uniform(-6.0, 6.0)
        return mel

    @staticmethod
    def _smooth(mel, kernel):
        """时间维平均，近似混响拖尾。"""
        tensor = torch.from_numpy(mel).t().unsqueeze(0)
        pooled = torch.nn.functional.avg_pool1d(tensor, kernel_size=kernel, stride=1, padding=kernel // 2)
        return (0.6 * tensor + 0.4 * pooled).squeeze(0).t().numpy()

    @staticmethod
    def _forward(model, device, mels):
        """批量前向，返回与输入同序的 log_probs 列表。"""
        lengths = [mel.shape[0] for mel in mels]
        order = np.argsort(lengths)
        results = [None] * len(mels)
        batch_size = 64
        for start in range(0, len(order), batch_size):
            indices = order[start : start + batch_size]
            chunk = [mels[index] for index in indices]
            max_len = max(mel.shape[0] for mel in chunk)
            padded = torch.zeros(len(chunk), max_len, chunk[0].shape[1])
            for row, mel in enumerate(chunk):
                padded[row, : mel.shape[0]] = torch.from_numpy(mel)
            with torch.no_grad(), torch.cuda.amp.autocast(enabled=device.type == "cuda"):
                logits = model(padded.to(device))
                log_probs = logits.float().log_softmax(dim=-1).cpu().numpy()
            out_lengths = model.logits_lengths(torch.tensor([mel.shape[0] for mel in chunk]))
            for row, index in enumerate(indices):
                results[index] = log_probs[row, : int(out_lengths[row])]
        return results

    @staticmethod
    def _iter_negative_blocks(records, limit):
        """把负样本按帧数切成块。"""
        block, frames = [], 0
        for record in records[:limit] if limit else records:
            block.append(record)
            frames += record["frames"]
            if frames >= BLOCK_FRAMES:
                yield block
                block, frames = [], 0
        if block:
            yield block

    @staticmethod
    def _collect_negative_peaks(model, banks, device, cmvn, records, limit, seed, noise_bank,
                                stage2=None):
        """负样本流上的峰值收集；每块只做一次前向，再交给各解码器打分。

        返回 ({解码器: (逐关键词峰值列表, 逐关键词帧号列表)}, 总时长小时数)。
        """
        rng = random.Random(seed)
        keyword_count = len(KEYWORDS)
        names = list(banks)
        values = {name: [[] for _ in range(keyword_count)] for name in names}
        frames = {name: [[] for _ in range(keyword_count)] for name in names}
        offset, peak_total = 0, 0
        for block_index, block in enumerate(RunnerCtcBaseline._iter_negative_blocks(records, limit)):
            mels = []
            for record in block:
                mel = read_item_mel("eval_neg", record)
                mel = normalize(torch.from_numpy(
                    RunnerCtcBaseline._simulate_mel(mel, rng, noise_bank)), cmvn).numpy()
                mels.append(mel)
            probs = RunnerCtcBaseline._forward(model, device, mels)
            block_frames = sum(log_probs.shape[0] for log_probs in probs)
            block_mel = np.concatenate(mels, axis=0)
            stream = np.concatenate(probs, axis=0)
            for name, bank in banks.items():
                confidence = bank.score(stream)
                for keyword_index in range(keyword_count):
                    peaks = pick_peaks(confidence[keyword_index], PEAK_THRESHOLD, MIN_GAP_FRAMES)
                    peaks = RunnerCtcBaseline._apply_stage2(
                        stage2, device, block_mel, peaks, keyword_index
                    )
                    peak_total += int(peaks.size)
                    values[name][keyword_index].extend(
                        confidence[keyword_index][peaks].tolist()
                    )
                    frames[name][keyword_index].extend((peaks + offset).tolist())
            offset += block_frames
            if device.type == "cuda":
                torch.cuda.empty_cache()  # Windows 不支持 expandable_segments，需手动回收
            if block_index % 5 == 0:
                print("[neg] 块 %d: 累计 %.1f 小时, 候选点 %d 个"
                      % (block_index, offset / 360000.0, peak_total), flush=True)
        return (values, frames), offset / 360000.0

    @staticmethod
    def _collect_positive_scores(model, banks, device, cmvn, limit, noise_bank, stage2=None):
        """正样本每条取逐关键词最高置信度，返回 ({解码器: 分数矩阵[N,K]}, 标签索引[N])。"""
        records = load_index("eval_pos", limit)
        rng = random.Random(2027)
        mels = []
        for record in records:
            mel = read_item_mel("eval_pos", record)
            mel = normalize(torch.from_numpy(
                RunnerCtcBaseline._simulate_mel(mel, rng, noise_bank)), cmvn).numpy()
            mels.append(mel)
        probs = RunnerCtcBaseline._forward(model, device, mels)
        scores = {name: np.zeros((len(records), len(KEYWORDS)), dtype=np.float32) for name in banks}
        for index, log_probs in enumerate(probs):
            for name, bank in banks.items():
                confidence = bank.score(log_probs)
                best = confidence.max(axis=1)
                if stage2 is not None:
                    best = RunnerCtcBaseline._apply_stage2_scores(
                        stage2, device, mels[index], confidence, best
                    )
                scores[name][index] = best
        labels = np.array(
            [KEYWORDS.index(record["keyword"]) if record.get("keyword") in KEYWORDS else -1
             for record in records]
        )
        return scores, labels

    @staticmethod
    def _threshold_for_budget(neg_values, budget):
        """取使触发数 <= budget 的阈值。"""
        if not neg_values:
            return 0.0
        ordered = np.sort(np.asarray(neg_values, dtype=np.float32))
        allowed = int(max(0, budget))
        if allowed >= ordered.size:
            return float(ordered.min()) - 0.01
        return float(ordered[-(allowed + 1)]) + 1e-6

    @staticmethod
    def _apply_report(neg_values, neg_frames, hours, pos_scores, pos_labels, targets):
        """按整机 FA24 预算标定逐词阈值并输出召回/误唤醒表，返回逐词阈值/召回汇总。"""
        report = {}
        for target in targets:
            budget = target / len(KEYWORDS) * hours / 24.0
            thresholds = [
                RunnerCtcBaseline._threshold_for_budget(neg_values[index], budget)
                for index in range(len(KEYWORDS))
            ]
            print("\n=== 整机 FA24<=%.0f (每词预算 %.2f 次/%.1f h) ===" % (target, budget, hours))
            print("关键词\t阈值\t召回率\t本词FA24\t跨词误触发率")
            recalls = []
            words = {}
            for index, keyword in enumerate(KEYWORDS):
                positives = pos_scores[pos_labels == index, index]
                recall = float((positives >= thresholds[index]).mean()) if positives.size else float("nan")
                recalls.append(recall)
                others = pos_labels != index
                cross = pos_scores[others, index]
                cross_rate = float((cross >= thresholds[index]).mean()) if cross.size else float("nan")
                false_alarms = float(
                    (np.asarray(neg_values[index], dtype=np.float32) >= thresholds[index]).sum()
                )
                print("%s\t%.2f\t%.3f\t%.1f\t%.3f"
                      % (keyword, thresholds[index], recall, false_alarms * 24.0 / max(hours, 1e-6),
                         cross_rate))
                words[keyword] = {
                    "threshold": round(thresholds[index], 6),
                    "recall": round(recall, 4),
                    "fa24": round(false_alarms * 24.0 / max(hours, 1e-6), 2),
                    "cross_rate": round(cross_rate, 4),
                }
            combined = RunnerCtcBaseline._combined_events(neg_values, neg_frames, thresholds)
            mean_recall = float(np.nanmean(recalls))
            print("平均召回率 %.3f | 整机实际误唤醒 %.1f 次/24h (%.1f h 中出现 %d 次)"
                  % (mean_recall, combined * 24.0 / max(hours, 1e-6), hours, combined))
            report["FA24<=%.0f" % target] = {
                "budget_per_word": round(budget, 4),
                "mean_recall": round(mean_recall, 4),
                "combined_fa24": round(combined * 24.0 / max(hours, 1e-6), 2),
                "words": words,
            }
        return report

    @staticmethod
    def _combined_events(neg_values, neg_frames, thresholds):
        """整机误唤醒：把各关键词超阈峰值按 1 秒桶去重合并计数。"""
        buckets = set()
        for index, threshold in enumerate(thresholds):
            values = np.asarray(neg_values[index], dtype=np.float32)
            if values.size == 0:
                continue
            frames = np.asarray(neg_frames[index], dtype=np.int64)
            hit = values >= threshold
            buckets.update((frames[hit] // 100).tolist())
        return len(buckets)

    def infer(self):
        """按 infer 段的 decoders 逐个解码器跑一遍收集 + 标定 + 报告，并写 *_infer.json。"""
        self._apply_infer_args()
        random.seed(self.seed)
        np.random.seed(self.seed)
        index_path = os.path.join(FEATURE_DIR, "eval_neg", "index.jsonl")
        if not os.path.exists(index_path):
            raise SystemExit("缺少负样本特征包，请先运行 build_features.py --split eval_neg")

        ckpt_path = self.ckpt
        if not os.path.isabs(ckpt_path):
            ckpt_path = os.path.join(PROJECT_ROOT, ckpt_path)
        model, vocab, device = self._apply_model(ckpt_path)
        cmvn = load_cmvn(CMVN_PATH)
        noise_bank = load_noise_bank()
        keyword_ids = [units_to_ids(keyword_to_units(word), vocab) for word in KEYWORDS]
        banks = {
            name: self._decoder_bank(name, keyword_ids, self.bonus) for name in self.decoders
        }
        records = load_index("eval_neg", self.neg_limit)
        print("[eval] 关键词 %d 个, 负样本 %d 条, 解码器 %s"
              % (len(KEYWORDS), len(records), ", ".join(self.decoders)))
        stage2 = None
        if self.stage2:
            from KWS.task.alarm_kws.search.stage2 import load_stage2

            stage2 = load_stage2(device=device)
            print("[eval] 二阶段校验: %s" % ("启用" if stage2 is not None else "未找到模型，跳过"))

        (neg_values, neg_frames), hours = self._collect_negative_peaks(
            model, banks, device, cmvn, records, self.neg_limit, self.seed, noise_bank, stage2
        )
        pos_scores, pos_labels = self._collect_positive_scores(
            model, banks, device, cmvn, self.pos_limit, noise_bank, stage2
        )
        print("[eval] 正样本 %d 条, 负样本时长 %.1f h" % (len(pos_labels), hours), flush=True)

        summary = {}
        for name in banks:
            print("\n" + "=" * 72)
            print("[decoder] %s" % name)
            report = self._apply_report(neg_values[name], neg_frames[name], hours,
                                        pos_scores[name], pos_labels, self.targets)
            summary[name] = {
                "targets": self.targets,
                "mean_recall": {key: value["mean_recall"] for key, value in report.items()},
                "words": {
                    keyword: {key: report[key]["words"][keyword] for key in report}
                    for keyword in KEYWORDS
                },
            }

        out = os.path.join(
            RUN_DIR, "%s_infer.json" % os.path.splitext(os.path.basename(ckpt_path))[0]
        )
        with open(out, "w", encoding="utf-8") as handle:
            json.dump({"ckpt": self.ckpt, "hours": round(hours, 3), "decoders": summary},
                      handle, ensure_ascii=False, indent=2)
        print("[out] %s" % out, flush=True)


RUNNER = RunnerCtcBaseline  # 供 KWS/train.py 统一入口按 --engine 分发


def main():
    if len(sys.argv) < 2 or sys.argv[1] not in ("train", "infer"):
        print("用法: python -m KWS.task.alarm_kws.engine.runner_ctc_baseline {train|infer}")
        raise SystemExit(2)
    runner = RunnerCtcBaseline(load_config("kws_ctc_baseline"))
    if sys.argv[1] == "train":
        runner.train()
    else:
        runner.infer()


# --- 为兼容其它模块保留的模块级别名（eval_cdc / eval_mfs 等仍按原名字 import）---
_apply_model = RunnerCtcBaseline._apply_model
_forward = RunnerCtcBaseline._forward
_simulate_mel = RunnerCtcBaseline._simulate_mel
_iter_negative_blocks = RunnerCtcBaseline._iter_negative_blocks
_threshold_for_budget = RunnerCtcBaseline._threshold_for_budget
_apply_report = RunnerCtcBaseline._apply_report


if __name__ == "__main__":
    main()
