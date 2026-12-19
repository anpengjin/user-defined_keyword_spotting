"""二阶段判别器：对关键词-填充候选点做 19 类(18 词 + 非关键词)窗口分类。

动机: CTC 后验上的关键词-填充打分只能说明"这段音素像关键词"，无法区分近音词
与真正的关键词；一线实践是用一个短窗分类器做校验。此前的贪心解码校验会误拒
真样本(召回 5.8%)，本模块改用可训练的窗口分类器。

训练数据:
    正样本 = TTS 合成关键词(训练音色) 的整句窗口
    负样本 = 真实语音随机窗口(AISHELL 训练集)
窗口长度 1.5 s(150 帧)，与盒端 2 s 块长对齐。
"""
import argparse
import json
import os
import random

import numpy as np
import torch
import torch.nn as nn

from KWS.task.alarm_kws.config import AUDIO, CMVN_PATH, KEYWORDS, RUN_DIR
from KWS.task.alarm_kws.dataset.data import augment_mel, load_cmvn, load_index, load_noise_bank, normalize, read_item_mel

WINDOW_FRAMES = 150
STAGE2_PATH = os.path.join(RUN_DIR, "stage2_best.pt")
NON_KEYWORD_LABEL = len(KEYWORDS)


class Stage2Net(nn.Module):
    """短窗分类网络：4 层卷积 + 全局池化，输入 [B, 1, 150, 40]。"""

    def __init__(self, n_classes, channels=48):
        super().__init__()
        blocks = []
        in_channels = 1
        for out_channels, stride in ((channels, 2), (channels * 2, 2), (channels * 2, 2), (channels * 2, 2)):
            blocks.extend([
                nn.Conv2d(in_channels, out_channels, 3, stride=stride, padding=1),
                nn.BatchNorm2d(out_channels),
                nn.ReLU(inplace=True),
            ])
            in_channels = out_channels
        self.features = nn.Sequential(*blocks)
        self.head = nn.Linear(in_channels, n_classes)

    def forward(self, mel):
        """mel: [B, T, F] -> logits [B, n_classes]"""
        hidden = self.features(mel.unsqueeze(1))
        hidden = hidden.mean(dim=(2, 3))
        return self.head(hidden)


def _apply_window(mel, center=None, frames=WINDOW_FRAMES, rng=None):
    """从音频 mel 中截取固定长度窗口，不足时首尾补帧。"""
    total = mel.shape[0]
    if center is None:
        center = total // 2
    start = int(center - frames // 2)
    if rng is not None:
        start += rng.randint(-20, 20)
    start = max(0, min(start, max(0, total - frames)))
    window = mel[start : start + frames]
    if window.shape[0] < frames:
        pad = frames - window.shape[0]
        left = pad // 2 if start > 0 else 0
        window = np.concatenate(
            [np.repeat(window[:1], left, axis=0), window,
             np.repeat(window[-1:], pad - left, axis=0)], axis=0
        )
    return window


class Stage2Dataset(torch.utils.data.Dataset):
    """正样本来自 TTS 关键词，负样本来自真实语音随机窗口。"""

    def __init__(self, positives, negatives, cmvn, noise_bank, train=True, neg_per_pos=4):
        self.positives = positives
        self.negatives = negatives
        self.cmvn = cmvn
        self.noise_bank = noise_bank
        self.train = train
        self.neg_per_pos = neg_per_pos

    def __len__(self):
        return len(self.positives) * (1 + self.neg_per_pos)

    def _positive(self, index):
        record = self.positives[index]
        mel = read_item_mel("train", record)
        if self.train:
            mel = augment_mel(mel, self.noise_bank)
        window = _apply_window(mel, None, WINDOW_FRAMES, random if self.train else None)
        return window, KEYWORDS.index(record["keyword"])

    def _negative(self):
        record = random.choice(self.negatives)
        mel = read_item_mel("train", record)
        start = random.randint(0, max(0, mel.shape[0] - WINDOW_FRAMES))
        window = mel[start : start + WINDOW_FRAMES]
        if self.train:
            window = augment_mel(window, self.noise_bank)
        return _apply_window(window), NON_KEYWORD_LABEL

    def __getitem__(self, index):
        position = index % (1 + self.neg_per_pos)
        window, label = (
            self._positive(index // (1 + self.neg_per_pos)) if position == 0 else self._negative()
        )
        tensor = normalize(torch.from_numpy(np.ascontiguousarray(window)), self.cmvn)
        return tensor, torch.tensor(label, dtype=torch.long)


def load_stage2(path=STAGE2_PATH, device=None):
    """载入二阶段模型；不存在返回 None。"""
    if not os.path.exists(path):
        return None
    state = torch.load(path, map_location="cpu")
    model = Stage2Net(len(KEYWORDS) + 1)
    model.load_state_dict(state["model"])
    if device is not None:
        model.to(device)
    model.eval()
    return model


def score_windows(model, device, windows):
    """批量给窗口打分，返回 [N, 19] 概率。"""
    if not windows:
        return np.zeros((0, len(KEYWORDS) + 1), dtype=np.float32)
    batch = torch.stack([torch.from_numpy(np.ascontiguousarray(window)) for window in windows])
    probs = []
    with torch.no_grad():
        for start in range(0, batch.shape[0], 256):
            logits = model(batch[start : start + 256].to(device))
            probs.append(logits.softmax(dim=-1).cpu().numpy())
    return np.concatenate(probs, axis=0)


def _apply_train(args):
    """训练二阶段判别器。"""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(2026)
    records = load_index("train")
    positives = [record for record in records if record.get("keyword") in KEYWORDS]
    negatives = [record for record in records if not record.get("keyword")]
    print("[stage2] 正样本 %d 条, 负样本池 %d 条" % (len(positives), len(negatives)))
    if args.limit:
        positives = positives[: args.limit]
        negatives = negatives[: max(1000, args.limit * 20)]
    dataset = Stage2Dataset(positives, negatives, load_cmvn(CMVN_PATH), load_noise_bank())
    loader = torch.utils.data.DataLoader(
        dataset, batch_size=args.batch_size, shuffle=True, num_workers=4, drop_last=True
    )
    model = Stage2Net(len(KEYWORDS) + 1).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    criterion = nn.CrossEntropyLoss()
    steps = 0
    for epoch in range(args.epochs):
        model.train()
        correct, total, loss_sum = 0, 0, 0.0
        for mel, label in loader:
            logits = model(mel.to(device))
            loss = criterion(logits, label.to(device))
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            steps += 1
            loss_sum += float(loss)
            correct += int((logits.argmax(dim=-1) == label.to(device)).sum())
            total += label.numel()
        print("[stage2] ep%d loss=%.4f acc=%.3f" % (epoch, loss_sum / max(1, steps), correct / max(1, total)),
              flush=True)
    torch.save({"model": model.state_dict(), "keywords": KEYWORDS}, STAGE2_PATH)
    print("[stage2] 保存 %s" % STAGE2_PATH)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=4)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--limit", type=int, default=0)
    args = parser.parse_args()
    _apply_train(args)


if __name__ == "__main__":
    main()
