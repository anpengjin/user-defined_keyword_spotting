"""把语料离线转换成 float16 Log-Mel 分片，训练/评估直接 memmap 读取。

这样做的原因: 波形在线增强受限于 CPU(约 95 条/秒)，500 h 级语料无法在可接受
时间内训练；改为离线特征后每个 epoch 只做内存拷贝 + SpecAug，GPU 成为瓶颈。

产物:
    data/work/features/<split>/index.jsonl  每条: 分片号/帧偏移/帧数/标签
    data/work/features/<split>/feat_XXXXX.f16
    data/work/cmvn.npz                      全局 CMVN(train 统计)
"""
import argparse
import json
import os

import numpy as np
import torch

from KWS.task.alarm_kws.config import AUDIO, CMVN_PATH, DEFAULT_FEATURE_SHARD_MB, FEATURE_DIR
from KWS.task.alarm_kws.dataset.data import LogMel

FEATURE_DIM = AUDIO["n_mels"]


class FeatureWriter:
    """按字节上限切分片，记录每条音频在分片内的帧偏移。"""

    def __init__(self, split_dir, shard_bytes):
        os.makedirs(split_dir, exist_ok=True)
        self.split_dir = split_dir
        self.shard_bytes = shard_bytes
        self.shard_index = -1
        self.offset = 0
        self.handle = None
        self._open_next()

    def _open_next(self):
        """切换到下一个分片文件。"""
        if self.handle is not None:
            self.handle.close()
        self.shard_index += 1
        path = os.path.join(self.split_dir, "feat_%05d.f16" % self.shard_index)
        self.handle = open(path, "wb")
        self.offset = 0

    def write(self, mel):
        """写入一条 [T, F] 的 mel，返回 (分片号, 帧偏移, 帧数)。"""
        data = mel.astype(np.float16)
        frames = data.shape[0]
        if self.offset > 0 and (self.offset + frames) * FEATURE_DIM * 2 > self.shard_bytes:
            self._open_next()
        data.tofile(self.handle)
        position = self.offset
        self.offset += frames
        return self.shard_index, position, frames

    def close(self):
        if self.handle is not None:
            self.handle.close()
            self.handle = None


def _load_manifest(path, limit=0):
    """读取 manifest 条目。"""
    items = []
    with open(path, "r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            items.append(json.loads(line))
            if limit and len(items) >= limit:
                break
    return items


def _read_wav(path):
    """读取任意格式音频为 16k 单声道；失败返回 None。"""
    import torchaudio

    try:
        wav, sample_rate = torchaudio.load(path)
    except Exception:
        return None
    if wav.shape[0] > 1:
        wav = wav.mean(dim=0, keepdim=True)
    if sample_rate != AUDIO["sample_rate"]:
        wav = torchaudio.functional.resample(wav, sample_rate, AUDIO["sample_rate"])
    return wav


def _iter_length_sorted(items):
    """按时长排序的输出索引，减少 batch 内补零浪费。"""
    durations = [item.get("dur") or 1.0 for item in items]
    return sorted(range(len(items)), key=lambda index: durations[index])


def _apply_split(split, manifest, limit, device, batch_size=32):
    """转换一个 split，返回 (写入条数, 总帧数)。波形读取用线程池并行解压。"""
    from concurrent.futures import ThreadPoolExecutor

    items = _load_manifest(manifest, limit)
    split_dir = os.path.join(FEATURE_DIR, split)
    writer = FeatureWriter(split_dir, DEFAULT_FEATURE_SHARD_MB * 1024 * 1024)
    logmel = LogMel().to(device)
    index_path = os.path.join(split_dir, "index.jsonl")
    order = _iter_length_sorted(items)
    kept, total_frames, skipped = 0, 0, 0
    with ThreadPoolExecutor(max_workers=8) as pool, open(index_path, "w", encoding="utf-8") as index_handle:
        for start in range(0, len(order), batch_size):
            indices = order[start : start + batch_size]
            waves = pool.map(_read_wav, [items[index]["wav"] for index in indices], chunksize=8)
            batch = []
            for index, wav in zip(indices, waves):
                if wav is None or wav.shape[1] < AUDIO["hop_length"] * 4:
                    skipped += 1
                    continue
                batch.append((index, wav))
            if not batch:
                continue
            max_len = max(wav.shape[1] for _, wav in batch)
            padded = torch.zeros(len(batch), 1, max_len)
            for row, (_index, wav) in enumerate(batch):
                padded[row, 0, : wav.shape[1]] = wav[0]
            with torch.no_grad():
                mels = logmel(padded.to(device)).cpu().numpy()
            for row, (index, wav) in enumerate(batch):
                frames = int(wav.shape[1] / AUDIO["hop_length"]) + 1
                shard, offset, written = writer.write(mels[row, :frames])
                item = items[index]
                record = {
                    "shard": shard,
                    "offset": offset,
                    "frames": written,
                    "ids": item.get("ids", []),
                    "units": item.get("units", []),
                    "dur": item.get("dur", written / 100.0),
                    "wav": item["wav"],
                }
                for key in ("keyword", "text", "voice", "spk"):
                    if key in item:
                        record[key] = item[key]
                index_handle.write(json.dumps(record, ensure_ascii=False) + "\n")
                kept += 1
                total_frames += written
            if kept // (batch_size * 100) != (kept + batch_size) // (batch_size * 100):
                print("[feature] %s %d/%d 条 (%.2f h)"
                      % (split, kept, len(items), total_frames / 360000.0), flush=True)
    writer.close()
    print("[feature] %s 完成 %d 条, 跳过 %d 条, %.2f 小时 -> %s"
          % (split, kept, skipped, total_frames / 360000.0, split_dir))
    return kept, total_frames


def _apply_cmvn(split, limit, device):
    """在 train 分片上累计一阶/二阶矩，生成全局 CMVN(memmap 顺序读，避免逐条 seek)。"""
    index_path = os.path.join(FEATURE_DIR, split, "index.jsonl")
    total = np.zeros(FEATURE_DIM, dtype=np.float64)
    total_sq = np.zeros(FEATURE_DIM, dtype=np.float64)
    count, current_shard, shard_data = 0, -1, None
    with open(index_path, "r", encoding="utf-8") as handle:
        for line_no, line in enumerate(handle):
            if limit and line_no >= limit:
                break
            record = json.loads(line)
            if record["shard"] != current_shard:
                current_shard = record["shard"]
                path = os.path.join(FEATURE_DIR, split, "feat_%05d.f16" % current_shard)
                shard_data = np.memmap(path, dtype=np.float16, mode="r").reshape(-1, FEATURE_DIM)
            frames = record["frames"]
            data = np.asarray(shard_data[record["offset"] : record["offset"] + frames], dtype=np.float32)
            total += data.sum(axis=0, dtype=np.float64)
            total_sq += np.square(data, dtype=np.float64).sum(axis=0)
            count += frames
    mean = total / max(1, count)
    variance = np.maximum(total_sq / max(1, count) - mean ** 2, 1e-6)
    std = np.sqrt(variance).clip(min=1e-3)
    np.savez(CMVN_PATH, mean=mean.astype(np.float32), std=std.astype(np.float32))
    print("[cmvn] 统计 %d 帧 -> %s" % (count, CMVN_PATH))


def _read_shard(split, shard, offset, frames):
    """从分片读取一条 mel(评估/可视化用)。"""
    path = os.path.join(FEATURE_DIR, split, "feat_%05d.f16" % shard)
    with open(path, "rb") as handle:
        handle.seek(offset * FEATURE_DIM * 2)
        buffer = handle.read(frames * FEATURE_DIM * 2)
    return np.frombuffer(buffer, dtype=np.float16).reshape(frames, FEATURE_DIM).astype(np.float32)


def _apply_noise_bank(device, clips=400, clip_seconds=5.0):
    """把 MUSAN/RIR 噪声离线转成 mel 拼接成一条长序列，供训练期 mel 域加噪。"""
    import glob

    from KWS.task.alarm_kws.config import EXTRACT_DIR, WORK_DIR

    musan_root = os.path.join(EXTRACT_DIR, "musan", "musan")
    if not os.path.isdir(musan_root):
        musan_root = os.path.join(EXTRACT_DIR, "musan")
    files = []
    for pattern in ("noise/**/*.wav", "music/**/*.wav"):
        files.extend(glob.glob(os.path.join(musan_root, pattern), recursive=True))
    if not files:
        print("[noise] 未找到 MUSAN 噪声，跳过噪声库构建")
        return
    random_pick = np.random.RandomState(2026)
    chosen = [files[index] for index in random_pick.choice(len(files), min(clips, len(files)), replace=False)]
    logmel = LogMel().to(device)
    clip_frames = int(clip_seconds * AUDIO["sample_rate"])
    bank = []
    for start in range(0, len(chosen), 16):
        batch = chosen[start : start + 16]
        waves = []
        for path in batch:
            wav = _read_wav(path)
            if wav is None or wav.shape[1] < clip_frames:
                wav = torch.zeros(1, clip_frames) if wav is None else wav.repeat(1, clip_frames // max(1, wav.shape[1]) + 1)
            offset = random_pick.randint(0, max(0, wav.shape[1] - clip_frames))
            waves.append(wav[:, offset : offset + clip_frames])
        padded = torch.stack(waves, dim=0)
        with torch.no_grad():
            mels = logmel(padded.to(device)).cpu().numpy()
        frames = int(clip_seconds * 100) + 1
        for row in range(mels.shape[0]):
            clip = mels[row, :frames]
            bank.append(clip - clip.mean())
    merged = np.concatenate(bank, axis=0).astype(np.float16)
    path = os.path.join(WORK_DIR, "noise_mels.npy")
    np.save(path, merged)
    print("[noise] %d 段 x %.0fs = %d 帧 -> %s"
          % (len(bank), clip_seconds, merged.shape[0], path))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--split", default="all", help="all 或 train,dev,eval_neg,eval_pos,eval_hardneg")
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--cmvn-limit", type=int, default=0, help="0 表示用全部训练数据统计")
    parser.add_argument("--noise", action="store_true", help="同时构建噪声 mel 库")
    args = parser.parse_args()
    from KWS.task.alarm_kws.config import (
        MANIFEST_DEV,
        MANIFEST_EVAL_HARDNEG,
        MANIFEST_EVAL_NEG,
        MANIFEST_EVAL_POS,
        MANIFEST_EXTRA_TRAIN,
        MANIFEST_TRAIN,
    )

    manifests = {
        "train": MANIFEST_TRAIN,
        "dev": MANIFEST_DEV,
        "eval_neg": MANIFEST_EVAL_NEG,
        "eval_pos": MANIFEST_EVAL_POS,
        "eval_hardneg": MANIFEST_EVAL_HARDNEG,
        "extra_pos": MANIFEST_EXTRA_TRAIN,
    }
    splits = list(manifests) if args.split == "all" else [s.strip() for s in args.split.split(",")]
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    for split in splits:
        if not os.path.exists(manifests[split]):
            print("[skip] 缺少 manifest: %s" % manifests[split])
            continue
        _apply_split(split, manifests[split], args.limit, device)
    if "train" in splits:
        _apply_cmvn("train", args.cmvn_limit, device)
    if args.noise:
        _apply_noise_bank(device)


if __name__ == "__main__":
    main()
