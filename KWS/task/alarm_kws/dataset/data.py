"""特征读取与数据集：离线 Log-Mel 分片 + mel 域增强 + SpecAug + 按长度分桶。

训练不再做波形级增强(CPU 是瓶颈)，改为:
    加性噪声(功率谱域正确混合) / 混响近似(时间平滑) / 电话带宽 / 随机增益 / SpecAug
"""
import json
import os
import random

import numpy as np
import torch
import torchaudio
from torch.utils.data import Dataset

from KWS.task.alarm_kws.config import AUDIO, FEATURE_DIR, TRAIN, WORK_DIR

FEATURE_DIM = AUDIO["n_mels"]
NOISE_BANK_PATH = os.path.join(WORK_DIR, "noise_mels.npy")


class LogMel(torch.nn.Module):
    """Log-Mel 特征，输出 [T, n_mels]，与盒端 C 实现参数一致。"""

    def __init__(self):
        super().__init__()
        self.mel = torchaudio.transforms.MelSpectrogram(
            sample_rate=AUDIO["sample_rate"],
            n_fft=AUDIO["n_fft"],
            win_length=AUDIO["win_length"],
            hop_length=AUDIO["hop_length"],
            n_mels=AUDIO["n_mels"],
            f_min=AUDIO["f_min"],
            f_max=AUDIO["f_max"],
            power=2.0,
            center=True,
        )

    def forward(self, wav):
        """wav: [1, T] -> [T', n_mels]；wav: [B, 1, T] -> [B, T', n_mels]"""
        spec = self.mel(wav)
        log_spec = torch.log(spec.clamp_min(AUDIO["log_floor"]))
        if wav.dim() == 3:
            return log_spec.squeeze(1).transpose(1, 2)
        return log_spec.squeeze(0).transpose(0, 1)


def load_cmvn(path):
    """载入全局均值/方差；缺失时返回 None。"""
    if not os.path.exists(path):
        return None
    data = np.load(path)
    mean = torch.from_numpy(data["mean"]).float()
    std = torch.from_numpy(data["std"]).float()
    return mean, std


def normalize(mel, cmvn):
    """应用全局 CMVN。"""
    if cmvn is None:
        return mel
    mean, std = cmvn
    return (mel - mean) / std


def load_shard(split, shard, cache={}):
    """按 split+分片号缓存 memmap，避免重复建映射。"""
    key = (split, shard)
    data = cache.get(key)
    if data is None:
        path = os.path.join(FEATURE_DIR, split, "feat_%05d.f16" % shard)
        data = np.memmap(path, dtype=np.float16, mode="r").reshape(-1, FEATURE_DIM)
        cache[key] = data
    return data


def read_item_mel(split, record):
    """读取一条记录的原始 log-mel(float32)。"""
    data = load_shard(split, record["shard"])
    frames = record["frames"]
    return np.asarray(data[record["offset"] : record["offset"] + frames], dtype=np.float32)


def load_noise_bank():
    """载入离线噪声 mel 库；缺失返回 None。"""
    if not os.path.exists(NOISE_BANK_PATH):
        return None
    return np.load(NOISE_BANK_PATH).astype(np.float32)


def augment_mel(mel, noise_bank):
    """mel 域增强：加噪 / 混响平滑 / 电话带宽 / 随机增益。"""
    if random.random() < 0.6 and noise_bank is not None:
        start = random.randint(0, max(0, noise_bank.shape[0] - mel.shape[0]))
        noise = noise_bank[start : start + mel.shape[0]]
        if noise.shape[0] == mel.shape[0]:
            snr = random.uniform(0.0, 20.0)
            gain = float(mel.mean() - snr - noise.mean())
            mel = np.logaddexp(mel, noise + gain)
    if random.random() < 0.25:
        mel = _smooth_time(mel, 3)
    if random.random() < 0.10:
        mel[:, :4] -= 2.0
        mel[:, -4:] -= 2.0
    mel = mel + random.uniform(-8.0, 6.0)
    return mel


def _smooth_time(mel, kernel):
    """时间平均近似晚期混响。"""
    tensor = torch.from_numpy(mel).t().unsqueeze(0)
    pooled = torch.nn.functional.avg_pool1d(tensor, kernel_size=kernel, stride=1, padding=kernel // 2)
    return (0.7 * tensor + 0.3 * pooled).squeeze(0).t().numpy()


def spec_augment(mel):
    """频域/时域遮挡，训练期正则。"""
    mel = mel.clone()
    frames, bins = mel.shape
    for _ in range(TRAIN["specaug_freq_masks"]):
        width = random.randint(0, TRAIN["specaug_freq_width"])
        start = random.randint(0, max(0, bins - width))
        mel[:, start : start + width] = 0.0
    for _ in range(TRAIN["specaug_time_masks"]):
        width = random.randint(0, TRAIN["specaug_time_width"])
        start = random.randint(0, max(0, frames - width))
        mel[start : start + width, :] = 0.0
    return mel


def load_index(split, limit=0):
    """读取特征索引(轻量元组，避免多 worker 复制大 dict)。"""
    path = os.path.join(FEATURE_DIR, split, "index.jsonl")
    records = []
    with open(path, "r", encoding="utf-8") as handle:
        for line in handle:
            item = json.loads(line)
            records.append(item)
            if limit and len(records) >= limit:
                break
    return records


class FeatureDataset(Dataset):
    """训练/验证数据集：memmap 读取离线特征，在线做 mel 域增强。"""

    def __init__(self, split, cmvn=None, train=True, noise_bank=None, records=None):
        self.split = split
        self.records = records if records is not None else load_index(split)
        self.cmvn = cmvn
        self.train = train
        self.noise_bank = noise_bank

    def __len__(self):
        return len(self.records)

    def __getitem__(self, index):
        record = self.records[index]
        mel = read_item_mel(self.split, record)
        if self.train:
            mel = augment_mel(mel, self.noise_bank)
        mel = torch.from_numpy(np.ascontiguousarray(mel))
        mel = normalize(mel, self.cmvn)
        if self.train:
            mel = spec_augment(mel)
        label = torch.tensor(record.get("ids", []), dtype=torch.long)
        return mel, label


def collate_batch(batch):
    """按 batch 内最大帧数补零，返回 mel/lens/labels/target_lens。"""
    mels, labels = zip(*batch)
    lengths = torch.tensor([mel.shape[0] for mel in mels], dtype=torch.long)
    max_len = int(lengths.max().item())
    padded = torch.zeros(len(mels), max_len, mels[0].shape[1])
    for index, mel in enumerate(mels):
        padded[index, : mel.shape[0]] = mel
    target_lens = torch.tensor([label.numel() for label in labels], dtype=torch.long)
    flat_labels = torch.cat(labels) if labels else torch.zeros(0, dtype=torch.long)
    return padded, lengths, flat_labels, target_lens


class BucketSampler(torch.utils.data.Sampler):
    """按音频时长分桶打乱，减少 batch 内补零浪费。"""

    def __init__(self, durations, batch_size, shuffle=True, bucket_scale=20,
                 max_frames=0, drop_small_labels=False):
        self.batch_size = batch_size
        self.shuffle = shuffle
        self.max_frames = max_frames
        self.durations = list(durations)
        self.buckets = []
        order = sorted(range(len(durations)), key=lambda i: durations[i])
        for start in range(0, len(order), bucket_scale * batch_size):
            self.buckets.append(order[start : start + bucket_scale * batch_size])

    def __iter__(self):
        buckets = list(self.buckets)
        if self.shuffle:
            random.shuffle(buckets)
        for bucket in buckets:
            bucket = list(bucket)
            if self.shuffle:
                random.shuffle(bucket)
            batch, frames = [], 0
            for index in bucket:
                batch.append(index)
                frames += self.durations[index]
                if len(batch) >= self.batch_size or (self.max_frames and frames >= self.max_frames):
                    yield batch
                    batch, frames = [], 0
            if batch:
                yield batch

    def __len__(self):
        average = sum(self.durations) / max(1, len(self.durations))
        if self.max_frames:
            effective = max(1, min(self.batch_size, int(self.max_frames / max(average, 1.0))))
        else:
            effective = self.batch_size
        return sum((len(b) + effective - 1) // effective for b in self.buckets)


def read_durations(split, records=None):
    """读取每条时长(帧数/100)，供分桶采样使用。"""
    records = records if records is not None else load_index(split)
    return [record["frames"] / 100.0 for record in records]
