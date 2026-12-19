"""用 YouTube 自动字幕(VTT)挖 18 个报警关键词的真实正样本。

比 faster-whisper CPU 转写快 60x+（下载+解析≈1s/条 vs ASR≈60s/条），
字幕准确率高：YouTube 自动字幕 zh-HK（粤语）可直接匹配普通话关键词
（因为大陆短剧正片对白基本是普通话/粤语混合，关键字形一致）。

流程: yt-dlp 下载自动字幕 -> 解析 VTT -> 正则匹配关键词 -> ffmpeg 从已有
音频切片段 -> 追加 data/web/manifest_pos.jsonl（与 mine_web_positive 共用）。
"""
import argparse
import json
import os
import re
import subprocess
import tempfile

import imageio_ffmpeg
import yt_dlp

from KWS.task.alarm_kws.config import KEYWORDS, PROJECT_ROOT

WEB_DIR = os.path.join(PROJECT_ROOT, "data", "web")
RAW_DIR = os.path.join(WEB_DIR, "raw")
SUBS_DIR = os.path.join(WEB_DIR, "subs")
POS_DIR = os.path.join(WEB_DIR, "pos")
RAW_META = os.path.join(WEB_DIR, "raw_meta.jsonl")
POS_MANIFEST = os.path.join(WEB_DIR, "manifest_pos.jsonl")
PAD_SECONDS = 0.3


def _parse_vtt_time(t):
    """'00:01:23.450' -> 83.45"""
    h, m, rest = t.split(":")
    s, ms = rest.split(".")
    return int(h) * 3600 + int(m) * 60 + int(s) + float("0." + ms)


def _apply_download_subs(video_id, out_dir):
    """下载自动字幕，返回本地路径（None 表示无字幕）。"""
    os.makedirs(out_dir, exist_ok=True)
    # 优先 zh-HK（YouTube 粤语自动字幕覆盖大陆短剧），其次 zh-Hans/zh-Hant
    langs = ["zh-HK", "zh-Hans", "zh-Hant", "zh"]
    for lang in langs:
        out_tmpl = os.path.join(out_dir, video_id + ".%(ext)s")
        opts = {
            "quiet": True, "no_warnings": True,
            "skip_download": True,
            "writesubtitles": True, "writeautomaticsub": True,
            "subtitleslangs": [lang],
            "subtitlesformat": "vtt",
            "outtmpl": out_tmpl,
        }
        with yt_dlp.YoutubeDL(opts) as ydl:
            try:
                ydl.download(["https://www.youtube.com/watch?v=" + video_id])
            except Exception:
                continue
        for fname in os.listdir(out_dir):
            if fname.startswith(video_id + ".") and fname.endswith(".vtt"):
                return os.path.join(out_dir, fname)
    return None


def _parse_vtt(path):
    """VTT -> [(start_sec, end_sec, text)]。"""
    with open(path, encoding="utf-8") as f:
        content = f.read()
    entries = []
    # 匹配 "HH:MM:SS.ms --> HH:MM:SS.ms\\n文本"
    pattern = re.compile(
        r"(\d{2}:\d{2}:\d{2}\.\d{3})\s+-->\s+(\d{2}:\d{2}:\d{2}\.\d{3})\s*\n(.*?)(?=\n\n|\Z)",
        re.DOTALL,
    )
    for m in pattern.finditer(content):
        start = _parse_vtt_time(m.group(1))
        end = _parse_vtt_time(m.group(2))
        text = re.sub(r"\s+", "", m.group(3))  # 去空白/换行
        if end - start >= 0.3 and text.strip():
            entries.append((start, end, text))
    return entries


def _normalize(text):
    return re.sub(r"[^\u4e00-\u9fff]", "", text)


def _apply_clip(wav_path, sample_rate, start, end, out_path):
    """用 ffmpeg 切片段（与 mine_web_positive 逻辑相同）。"""
    ffmpeg = imageio_ffmpeg.get_ffmpeg_exe()
    subprocess.run(
        [ffmpeg, "-y", "-loglevel", "error", "-i", wav_path,
         "-ss", "%.3f" % max(0, start - PAD_SECONDS),
         "-to", "%.3f" % (end + PAD_SECONDS),
         "-ar", "16000", "-ac", "1", out_path],
        check=True,
    )
    return (end + PAD_SECONDS) - max(0, start - PAD_SECONDS)


def _mine_record(record, ffmpeg_path, dedup_keys):
    """从字幕挖关键词，返回新写入条数。"""
    video_id = record["video"]
    wav_path = record["wav"]
    subs_path = os.path.join(SUBS_DIR, video_id + ".zh-HK.vtt")
    if not os.path.exists(subs_path):
        if os.path.exists(os.path.join(SUBS_DIR, video_id + ".zh-Hans.vtt")):
            subs_path = os.path.join(SUBS_DIR, video_id + ".zh-Hans.vtt")
        elif os.path.exists(os.path.join(SUBS_DIR, video_id + ".zh-Hant.vtt")):
            subs_path = os.path.join(SUBS_DIR, video_id + ".zh-Hant.vtt")
        else:
            subs_path = None
    if subs_path is None:
        return 0

    if not os.path.exists(wav_path):
        return 0
    import soundfile as sf
    _wav, sr = sf.read(wav_path, dtype="float32")
    del _wav

    entries = _parse_vtt(subs_path)
    count = 0
    with open(POS_MANIFEST, "a", encoding="utf-8", buffering=1) as manifest:
        for start, end, text in entries:
            norm = _normalize(text)
            for word in KEYWORDS:
                if word not in norm:
                    continue
                key = (video_id, int(start * 100), word)
                if key in dedup_keys:
                    continue
                out_dir = os.path.join(POS_DIR, word)
                os.makedirs(out_dir, exist_ok=True)
                out_path = os.path.join(out_dir, "%s_%d.wav" % (video_id, int(start * 100)))
                try:
                    _apply_clip(wav_path, sr, start, end, out_path)
                except Exception as e:
                    print("[subs] 切分失败 %s: %s" % (key, str(e)[:60]), flush=True)
                    continue
                duration = min(end + PAD_SECONDS,
                               int(os.path.getsize(out_path)) / max(1, sr))
                manifest.write(json.dumps({
                    "wav": out_path, "keyword": word, "text": text,
                    "dur": round(duration, 3),
                    "source": "web-subs", "video": video_id,
                    "title": record.get("title", ""),
                }, ensure_ascii=False) + "\n")
                dedup_keys.add(key)
                count += 1
    return count


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--limit", type=int, default=0, help="只处理前 N 条")
    parser.add_argument("--skip", type=int, default=0)
    parser.add_argument("--no-download", action="store_true", help="跳过字幕下载(用已有)")
    args = parser.parse_args()

    if not os.path.exists(RAW_META):
        raise SystemExit("缺少 %s" % RAW_META)
    os.makedirs(SUBS_DIR, exist_ok=True)

    records = [json.loads(line) for line in open(RAW_META, encoding="utf-8")]
    records = records[args.skip:]
    if args.limit:
        records = records[: args.limit]

    dedup_keys = set()
    if os.path.exists(POS_MANIFEST):
        for line in open(POS_MANIFEST, encoding="utf-8"):
            row = json.loads(line)
            fname = os.path.basename(row["wav"])
            start_ms = int(fname.rsplit("_", 1)[-1].replace(".wav", ""))
            dedup_keys.add((row["video"], start_ms, row["keyword"]))
        print("[subs] 已加载 %d 条历史去重键" % len(dedup_keys), flush=True)

    total = 0
    for idx, record in enumerate(records):
        vid = record["video"]
        if not args.no_download:
            existing = [f for f in os.listdir(SUBS_DIR) if f.startswith(vid + ".") and f.endswith(".vtt")]
            if not existing:
                _apply_download_subs(vid, SUBS_DIR)
        hit = _mine_record(record, imageio_ffmpeg.get_ffmpeg_exe(), dedup_keys)
        total += hit
        print("[subs] %d/%d %s 命中 %d 条 (累计 %d)"
              % (idx + 1, len(records), vid, hit, total), flush=True)
    print("[subs] 共新增 %d 条 -> %s" % (total, POS_MANIFEST), flush=True)


if __name__ == "__main__":
    main()
