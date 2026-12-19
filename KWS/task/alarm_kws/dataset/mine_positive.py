"""用 ASR 从抓取的真实音频里切出含关键词的片段，作为真实正样本。

数据来源: fetch_web_audio.py 抓取的短剧/影视音轨(16k 单声道 wav)。
流程: faster-whisper 转写(带时间戳) -> 文本归一化 -> 子串匹配 18 个关键词 ->
      按句边界切出片段 -> 写到 data/web/pos/<keyword>/ 并追加 manifest。

关键: 长音频(> 15min) 在 Windows 上 faster-whisper + VAD 容易卡死或耗时爆炸，
      所以默认 60s 分段独立转写再合并时间戳，关闭 VAD 用 beam_size=1 更稳。
      段间重叠 2s，避免段边界关键词被切断。
"""
import argparse
import json
import os
import re
import tempfile

import numpy as np
import soundfile as sf
from faster_whisper import WhisperModel

from KWS.task.alarm_kws.config import KEYWORDS, PROJECT_ROOT

WEB_DIR = os.path.join(PROJECT_ROOT, "data", "web")
DEFAULT_META = os.path.join(WEB_DIR, "raw_meta.jsonl")
POS_DIR = os.path.join(WEB_DIR, "pos")
POS_MANIFEST = os.path.join(WEB_DIR, "manifest_pos.jsonl")
PAD_SECONDS = 0.3
MIN_CLIP, MAX_CLIP = 0.5, 8.0


def _normalize_text(text):
    """只保留汉字，便于子串匹配(ASR 带标点/空格)。"""
    return re.sub(r"[^\u4e00-\u9fff]", "", text)


def _apply_clip(wav, sample_rate, start, end, out_path):
    """按时间切片段并写 wav，返回时长(秒)。"""
    left = max(0, int((start - PAD_SECONDS) * sample_rate))
    right = min(wav.shape[0], int((end + PAD_SECONDS) * sample_rate))
    clip = wav[left:right]
    sf.write(out_path, clip, sample_rate)
    return clip.shape[0] / float(sample_rate)


def _mine_record(model, wav_path, segment_sec=60, overlap_sec=2,
                 use_vad=False, min_silence_ms=150, beam_size=1):
    """分段转写一条音频再合并，返回 [(关键词, 起始秒, 结束秒, 文本)]。

    短音频(<=segment_sec)直接整段转写；长音频按 segment_sec 一段，
    段间重叠 overlap_sec，时间戳平移回全局坐标后按段间边界去重。
    """
    data, sr = sf.read(wav_path, dtype="float32")
    if data.ndim > 1:
        data = data.mean(axis=1)
    total_sec = len(data) / float(sr)

    if total_sec <= segment_sec:
        segs, _info = model.transcribe(
            wav_path, language="zh",
            vad_filter=use_vad,
            vad_parameters={"min_silence_duration_ms": min_silence_ms} if use_vad else None,
            beam_size=beam_size,
        )
        segments = list(segs)
    else:
        seg_dir = tempfile.mkdtemp(prefix="mine_seg_")
        step = segment_sec - overlap_sec
        paths = []
        offsets = []
        start_i = 0
        while True:
            s_p = int(start_i * sr)
            e_p = int(min(len(data), (start_i + segment_sec) * sr))
            if s_p >= len(data):
                break
            out = os.path.join(seg_dir, "seg%05d.wav" % len(paths))
            sf.write(out, data[s_p:e_p], sr)
            paths.append(out)
            offsets.append(start_i)
            start_i += step

        segments = []
        for path, offset in zip(paths, offsets):
            segs, _ = model.transcribe(
                path, language="zh",
                vad_filter=use_vad,
                vad_parameters={"min_silence_duration_ms": min_silence_ms} if use_vad else None,
                beam_size=beam_size,
            )
            for s in segs:
                s.start += offset
                s.end += offset
                segments.append(s)
        # 清理临时目录
        import shutil
        shutil.rmtree(seg_dir, ignore_errors=True)

    # 段间重叠会产生重复 segment，按 (start 取整 200ms, text) 去重
    seen = set()
    deduped = []
    for s in segments:
        key = (int(s.start * 5), s.text.strip())
        if key in seen:
            continue
        seen.add(key)
        deduped.append(s)
    segments = deduped

    hits = []
    for segment in segments:
        text = _normalize_text(segment.text)
        span = segment.end - segment.start
        if not MIN_CLIP <= span <= MAX_CLIP:
            continue
        for word in KEYWORDS:
            if word in text:
                hits.append((word, segment.start, segment.end, segment.text.strip()))
    return hits


def _apply_record(model, record, manifest, segment_sec=60,
                  use_vad=False, min_silence_ms=150, beam_size=1,
                  dedup_keys=None):
    """处理一条原始音频，切出所有命中的关键词片段。"""
    wav, sample_rate = sf.read(record["wav"], dtype="float32")
    if wav.ndim > 1:
        wav = wav.mean(axis=1)
    count = 0
    for word, start, end, text in _mine_record(
        model, record["wav"], segment_sec,
        use_vad=use_vad, min_silence_ms=min_silence_ms, beam_size=beam_size,
    ):
        key = (record["video"], int(start * 100), word)
        if dedup_keys is not None and key in dedup_keys:
            continue
        out_dir = os.path.join(POS_DIR, word)
        os.makedirs(out_dir, exist_ok=True)
        out_path = os.path.join(out_dir, "%s_%d.wav" % (record["video"], int(start * 100)))
        duration = _apply_clip(wav, sample_rate, start, end, out_path)
        row = json.dumps({
            "wav": out_path, "keyword": word, "text": text, "dur": duration,
            "source": "web", "video": record["video"], "title": record.get("title", ""),
        }, ensure_ascii=False)
        manifest.write(row + "\n")
        if dedup_keys is not None:
            dedup_keys.add(key)
        count += 1
    return count


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="small", help="faster-whisper 模型大小")
    parser.add_argument("--compute-type", default="int8")
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--skip", type=int, default=0)
    parser.add_argument("--manifest", default=DEFAULT_META,
                        help="原始音频 manifest 路径(默认 raw_meta.jsonl)")
    parser.add_argument("--segment-sec", type=int, default=60,
                        help="长音频分段秒数(<=该值整段转写)")
    parser.add_argument("--use-vad", action="store_true",
                        help="启用 VAD(默认关闭，Windows 长音频+VAD 不稳定)")
    parser.add_argument("--threads", type=int, default=6, help="CPU 线程数")
    parser.add_argument("--beam-size", type=int, default=1,
                        help="beam_size(默认 1 最快最稳；长关键词歧义多时可试 3)")
    parser.add_argument("--no-dedup", action="store_true")
    args = parser.parse_args()

    if not os.path.exists(args.manifest):
        raise SystemExit("缺少 manifest: %s" % args.manifest)
    records = [json.loads(line) for line in open(args.manifest, encoding="utf-8")]
    records = records[args.skip:]
    if args.limit:
        records = records[: args.limit]
    print("[mine] 待处理 %d 条 manifest=%s seg=%ds vad=%s beam=%d threads=%d"
          % (len(records), args.manifest, args.segment_sec,
             args.use_vad, args.beam_size, args.threads), flush=True)

    model = WhisperModel(args.model, device="cpu", compute_type=args.compute_type,
                         cpu_threads=args.threads)

    dedup_keys = None if args.no_dedup else set()
    if dedup_keys is not None and os.path.exists(POS_MANIFEST):
        for line in open(POS_MANIFEST, encoding="utf-8"):
            row = json.loads(line)
            fname = os.path.basename(row["wav"])
            try:
                start_ms = int(fname.rsplit("_", 1)[-1].replace(".wav", ""))
            except ValueError:
                continue
            dedup_keys.add((row["video"], start_ms, row["keyword"]))
        print("[mine] 已加载 %d 条历史记录用于去重" % len(dedup_keys), flush=True)

    total = 0
    with open(POS_MANIFEST, "a", encoding="utf-8", buffering=1) as manifest:
        for index, record in enumerate(records):
            hit = _apply_record(
                model, record, manifest,
                segment_sec=args.segment_sec,
                use_vad=args.use_vad, beam_size=args.beam_size,
                dedup_keys=dedup_keys,
            )
            total += hit
            print("[mine] %d/%d %s dur=%ss 命中 %d 条 (累计 %d)"
                  % (index + 1, len(records), record["video"],
                     record["duration"], hit, total), flush=True)
    print("[mine] 共切出 %d 条新真实正样本 -> %s" % (total, POS_MANIFEST), flush=True)


if __name__ == "__main__":
    main()
