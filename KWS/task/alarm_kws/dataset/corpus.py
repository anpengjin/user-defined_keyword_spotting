"""语料准备：解析 AISHELL-1/3 标注 -> 拼音单元词表 -> 训练/验证/评估 manifest。

说话人划分:
    AISHELL-1  train -> 训练, dev -> 阈值标定, test -> 误唤醒流
    AISHELL-3  前 30 个说话人留作评估，其余参与训练
负样本:
    Primewords(朗读, 电话通道) + KeSpeech(多方言, 近/远场) + AISHELL 留出集，
    合计约 500 小时真实语音，用于统计 24h 误唤醒率与训练二阶段判别器。
"""
import argparse
import csv
import glob
import json
import os
import random
import re
from collections import Counter

from tqdm import tqdm

from KWS.task.alarm_kws.config import (
    AUDIO,
    EXTRACT_DIR,
    KEYWORDS,
    MANIFEST_DEV,
    MANIFEST_EVAL_HARDNEG,
    MANIFEST_EVAL_NEG,
    MANIFEST_EVAL_POS,
    MANIFEST_TRAIN,
    RAW_DIR,
    TTS_DIR,
    VOCAB_PATH,
    WORK_DIR,
)
from KWS.task.alarm_kws.label import build_vocab, keyword_to_units, save_vocab, text_to_units, units_to_ids

AISHELL1_ROOT = os.path.join(EXTRACT_DIR, "aishell1")
AISHELL3_ROOT = os.path.join(EXTRACT_DIR, "aishell3")
PRIMEWORDS_ROOT = os.path.join(EXTRACT_DIR, "primewords")
KESPEECH_ROOT = os.path.join(EXTRACT_DIR, "kespeech")
HELD_OUT_AISHELL3_SPEAKERS = 30

# 负样本时长配额(小时)：真实语音总时长约 500 h，远超 24 h 评估窗
NEG_HOURS_PRIMEWORDS = 100.0
NEG_HOURS_KESPEECH = 380.0
NEG_MAX_FILES_PER_CORPUS = 400000


def _iter_aishell1(csv_path, split_root):
    """解析 AISHELL-1 csv，产出 (wav 路径, 文本)，兼容压缩包内多一层目录。"""
    with open(csv_path, "r", encoding="utf-8") as handle:
        reader = csv.reader(handle)
        next(reader, None)
        for row in reader:
            if len(row) < 2:
                continue
            relative = row[0].replace("\\", "/")
            wav_path = os.path.join(split_root, relative.replace("/", os.sep))
            if not os.path.exists(wav_path):
                stripped = os.path.join(split_root, *relative.split("/")[1:])
                wav_path = stripped if os.path.exists(stripped) else wav_path
            yield wav_path, row[1].replace(" ", "")


def _iter_aishell3(root):
    """解析 AISHELL-3 每说话人的 prosody/prosody.txt，用 pypinyin 统一标注。"""
    for prosody_path in glob.glob(os.path.join(root, "**", "prosody", "prosody.txt"), recursive=True):
        speaker = os.path.basename(os.path.dirname(os.path.dirname(prosody_path)))
        wav_dir = os.path.join(os.path.dirname(os.path.dirname(prosody_path)), "wav")
        with open(prosody_path, "r", encoding="utf-8") as handle:
            for line in handle:
                if not line.strip() or line.startswith("\t"):
                    continue
                fields = line.rstrip("\n").split("\t")
                if len(fields) < 2:
                    continue
                utterance_id = fields[0].strip()
                text = re.sub(r"#\d+", "", fields[1]).strip()
                if not text:
                    continue
                wav_path = os.path.join(wav_dir, utterance_id + ".wav")
                yield wav_path, text, speaker, text_to_units(text)


def _speaker_of(wav_path):
    """从路径推断说话人 id。"""
    return os.path.basename(os.path.dirname(wav_path))


def _collect_train_pairs():
    """收集训练数据 (wav, spk, units) 与留出集。"""
    train_pairs, dev_pairs, test_pairs = [], [], []
    train_csv = os.path.join(RAW_DIR, "speech_asr_aishell_trainsets.csv")
    if os.path.exists(train_csv):
        for wav_path, text in tqdm(_iter_aishell1(train_csv, AISHELL1_ROOT), desc="aishell1-train"):
            if os.path.exists(wav_path):
                train_pairs.append((wav_path, _speaker_of(wav_path), text_to_units(text)))
    dev_csv = os.path.join(RAW_DIR, "speech_asr_aishell_devsets.csv")
    if os.path.exists(dev_csv):
        for wav_path, text in tqdm(_iter_aishell1(dev_csv, AISHELL1_ROOT), desc="aishell1-dev"):
            if os.path.exists(wav_path):
                dev_pairs.append((wav_path, _speaker_of(wav_path), text_to_units(text)))
    test_csv = os.path.join(RAW_DIR, "speech_asr_aishell_testsets.csv")
    if os.path.exists(test_csv):
        for wav_path, _text in tqdm(_iter_aishell1(test_csv, AISHELL1_ROOT), desc="aishell1-test"):
            if os.path.exists(wav_path):
                test_pairs.append((wav_path, _speaker_of(wav_path), []))

    held_out = _aishell3_held_out_speakers()
    for wav_path, _text, speaker, units in tqdm(_iter_aishell3_safe(), desc="aishell3"):
        if speaker in held_out:
            test_pairs.append((wav_path, speaker, units))
        else:
            train_pairs.append((wav_path, speaker, units))
    return train_pairs, dev_pairs, test_pairs


def _aishell3_held_out_speakers():
    """按说话人目录排序取前 N 个作为评估集，保证训练/评估说话人不重叠。"""
    if not os.path.isdir(AISHELL3_ROOT):
        return set()
    speakers = sorted(
        os.path.basename(os.path.dirname(os.path.dirname(path)))
        for path in glob.glob(
            os.path.join(AISHELL3_ROOT, "**", "prosody", "prosody.txt"), recursive=True
        )
    )
    return set(speakers[:HELD_OUT_AISHELL3_SPEAKERS])


def _iter_aishell3_safe():
    """AISHELL-3 数据缺失时返回空迭代。"""
    if not os.path.isdir(AISHELL3_ROOT):
        return iter(())
    return _iter_aishell3(AISHELL3_ROOT)


def _audio_files(root, patterns):
    """递归收集指定后缀的音频文件(排序保证可复现)。"""
    files = []
    for pattern in patterns:
        files.extend(glob.glob(os.path.join(root, "**", pattern), recursive=True))
    files.sort()
    return files


def _audio_duration(path):
    """读音频头获取时长；wav 优先用文件大小估算。"""
    if path.lower().endswith(".wav"):
        try:
            return max(0.0, (os.path.getsize(path) - 44) / (2.0 * AUDIO["sample_rate"]))
        except OSError:
            return -1.0
    try:
        import soundfile as sf

        info = sf.info(path)
        return info.frames / float(info.samplerate)
    except Exception:
        return -1.0


def _sample_negatives(root, patterns, target_hours, seed, max_files):
    """按时长配额随机采样负样本文件，返回 [(path, speaker, dur)]。"""
    files = _audio_files(root, patterns)
    if not files:
        return []
    if len(files) > max_files:
        random.Random(seed).shuffle(files)
        files = files[:max_files]
    picked, hours = [], 0.0
    for path in tqdm(files, desc="neg-%s" % os.path.basename(root)):
        duration = _audio_duration(path)
        if duration < 0.5 or duration > 30.0:
            continue
        picked.append((path, _speaker_of(path), duration))
        hours += duration / 3600.0
        if hours >= target_hours:
            break
    print("[neg] %s 采样 %d 条 = %.1f 小时" % (root, len(picked), hours))
    return picked


def _collect_eval_negatives():
    """真实负样本：Primewords + KeSpeech + AISHELL 留出集，合计约 500 小时。"""
    negatives = []
    for root, patterns, hours in (
        (PRIMEWORDS_ROOT, ("*.mp3", "*.wav"), NEG_HOURS_PRIMEWORDS),
        (KESPEECH_ROOT, ("*.wav",), NEG_HOURS_KESPEECH),
    ):
        if os.path.isdir(root):
            negatives.extend(
                _sample_negatives(root, patterns, hours, 2026, NEG_MAX_FILES_PER_CORPUS)
            )
    return negatives


def _apply_vocab():
    """扫描训练文本统计单元频次并保存词表(强制包含 18 个关键词的全部单元)。"""
    counter = Counter()
    train_pairs, _, _ = _collect_train_pairs()
    counter.update(unit for _, _, units in train_pairs for unit in units)
    extra = []
    for keyword in KEYWORDS:
        for unit in keyword_to_units(keyword):
            if unit not in extra:
                extra.append(unit)
    vocab = build_vocab(counter, min_count=50, extra_units=extra)
    save_vocab(vocab, VOCAB_PATH)
    print("[vocab] 单元数 %d -> %s" % (len(vocab), VOCAB_PATH))
    missing = [unit for unit in extra if unit not in vocab]
    print("[vocab] 关键词单元缺失: %s" % (missing or "无"))


def _write_manifest(pairs, path, vocab, need_units=True):
    """写出 manifest，过滤过短/过长或单元为空的样本(支持传入已算好的时长)。"""
    os.makedirs(os.path.dirname(path), exist_ok=True)
    kept = 0
    with open(path, "w", encoding="utf-8") as handle:
        for pair in pairs:
            wav_path, speaker, units = pair[0], pair[1], pair[2]
            duration = pair[3] if len(pair) > 3 else _audio_duration(wav_path)
            if duration < 0.4 or duration > 20.0:
                continue
            ids = units_to_ids(units, vocab)
            if need_units and len(ids) < 4:
                continue
            record = {
                "wav": wav_path,
                "spk": speaker,
                "dur": duration,
                "units": units,
                "ids": ids,
            }
            if len(pair) > 4 and pair[4]:
                record.update(pair[4])
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")
            kept += 1
    print("[manifest] %d 条 -> %s" % (kept, path))


def _tts_pairs(split):
    """读取 TTS 合成 manifest，返回 [(wav, voice, units, dur, {keyword, text})]。"""
    path = os.path.join(WORK_DIR, "tts_%s.jsonl" % split)
    if not os.path.exists(path):
        print("[warn] 缺少 TTS manifest: %s" % path)
        return []
    pairs = []
    with open(path, "r", encoding="utf-8") as handle:
        for line in handle:
            item = json.loads(line)
            duration = _audio_duration(item["wav"])
            extra = {"keyword": item.get("keyword", ""), "text": item.get("text", "")}
            pairs.append((item["wav"], item["voice"], item["units"], duration, extra))
    return pairs


def _apply_manifest_positive():
    """生成 train/dev/eval_pos/eval_hardneg(不依赖大规模负样本语料)。"""
    from KWS.task.alarm_kws.label import load_vocab

    vocab = load_vocab(VOCAB_PATH)
    train_pairs, dev_pairs, _test_pairs = _collect_train_pairs()
    train_pairs.extend(_tts_pairs("train_pos"))
    _write_manifest(train_pairs, MANIFEST_TRAIN, vocab)
    _write_manifest(dev_pairs, MANIFEST_DEV, vocab)

    eval_pairs = _tts_pairs("eval_pos")
    _write_manifest(eval_pairs, MANIFEST_EVAL_POS, vocab, need_units=False)
    _write_manifest(eval_pairs, MANIFEST_EVAL_HARDNEG, vocab, need_units=False)


def _apply_manifest_negative():
    """生成 eval_neg：AISHELL 留出集 + Primewords + KeSpeech 约 500 小时真实语音。"""
    from KWS.task.alarm_kws.label import load_vocab

    vocab = load_vocab(VOCAB_PATH)
    _train_pairs, _dev_pairs, test_pairs = _collect_train_pairs()
    negatives = [
        (wav_path, speaker, [], _audio_duration(wav_path)) for wav_path, speaker, _ in test_pairs
    ]
    negatives.extend(
        (wav_path, speaker, [], duration)
        for wav_path, speaker, duration in _collect_eval_negatives()
    )
    _write_manifest(negatives, MANIFEST_EVAL_NEG, vocab, need_units=False)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--stage", default="all", choices=["vocab", "train", "neg", "all"],
        help="vocab=词表, train=训练/验证/正样本, neg=负样本流, all=全部",
    )
    args = parser.parse_args()
    os.makedirs(WORK_DIR, exist_ok=True)
    if args.stage in ("vocab", "all", "train", "neg"):
        if not os.path.exists(VOCAB_PATH):
            _apply_vocab()
    if args.stage in ("train", "all"):
        _apply_manifest_positive()
    if args.stage in ("neg", "all"):
        _apply_manifest_negative()


if __name__ == "__main__":
    main()
