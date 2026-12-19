"""从视频网站抓取真实中文音频，供关键词正样本挖掘。

流程: yt-dlp 搜索与关键词相关的短视频/影视片段 -> 下载音轨 -> ffmpeg 转 16k 单声道
wav。随后用 mine_web_positive.py 做 ASR 转写，切出真正含关键词的片段。
"""
import argparse
import json
import os
import time

import imageio_ffmpeg
import yt_dlp

from KWS.task.alarm_kws.config import KEYWORDS, PROJECT_ROOT

WEB_DIR = os.path.join(PROJECT_ROOT, "data", "web")
RAW_DIR = os.path.join(WEB_DIR, "raw")
META_PATH = os.path.join(WEB_DIR, "raw_meta.jsonl")
MIN_SECONDS, MAX_SECONDS = 60, 3600


def _apply_queries(word):
    """为一个关键词生成搜索查询；短剧全集台词密集，命中率高。"""
    return ["%s 短剧 全集" % word, "%s 短剧 名场面" % word, "%s 打架 吵架 片段" % word]


def _is_chinese_title(title):
    """标题必须含汉字且不含假名/韩文，避免抓到日韩素材。"""
    if any("\u3040" <= ch <= "\u30ff" for ch in title):
        return False
    if any("\uac00" <= ch <= "\ud7af" for ch in title):
        return False
    return any("\u4e00" <= ch <= "\u9fff" for ch in title)


def _search(query, count):
    """搜索候选视频，返回 [(id, 标题, 时长)]，按时长与语种过滤。"""
    options = {
        "quiet": True, "no_warnings": True, "extract_flat": True,
        "skip_download": True, "ignoreerrors": True,
    }
    with yt_dlp.YoutubeDL(options) as ydl:
        info = ydl.extract_info("ytsearch%d:%s" % (count, query), download=False) or {}
    videos = []
    for entry in info.get("entries") or []:
        if not entry:
            continue
        duration = entry.get("duration") or 0
        if not MIN_SECONDS <= duration <= MAX_SECONDS:
            continue
        if not _is_chinese_title(entry.get("title", "")):
            continue
        videos.append((entry["id"], entry.get("title", ""), duration))
    return videos


def _apply_download(video_id, ffmpeg_path):
    """下载音轨并转 16k 单声道 wav，返回路径(失败返回 None)。"""
    os.makedirs(RAW_DIR, exist_ok=True)
    wav_path = os.path.join(RAW_DIR, video_id + ".wav")
    if os.path.exists(wav_path):
        return wav_path
    options = {
        "format": "bestaudio/best",
        "outtmpl": os.path.join(RAW_DIR, video_id + ".%(ext)s"),
        "quiet": True, "no_warnings": True, "noplaylist": True,
        "ffmpeg_location": ffmpeg_path, "ignoreerrors": True,
    }
    with yt_dlp.YoutubeDL(options) as ydl:
        ydl.download(["https://www.youtube.com/watch?v=" + video_id])
    sources = [
        name for name in os.listdir(RAW_DIR)
        if name.startswith(video_id + ".") and not name.endswith(".wav")
    ]
    if not sources:
        return None
    import subprocess

    subprocess.run(
        [ffmpeg_path, "-y", "-loglevel", "error", "-i", os.path.join(RAW_DIR, sources[0]),
         "-ar", "16000", "-ac", "1", wav_path],
        check=True,
    )
    os.remove(os.path.join(RAW_DIR, sources[0]))
    return wav_path


def _apply_word(word, args, ffmpeg_path, rows):
    """为一个关键词下载最多 per_word 条音频。"""
    picked = 0
    for query in _apply_queries(word):
        for video_id, title, duration in _search(query, args.search_count):
            if picked >= args.per_word:
                return
            if os.path.exists(os.path.join(RAW_DIR, video_id + ".wav")):
                continue  # 已下载过，避免重复写元数据
            wav = _apply_download(video_id, ffmpeg_path)
            if wav is None:
                continue
            rows.append({"keyword": word, "video": video_id, "title": title,
                         "duration": duration, "wav": wav})
            picked += 1
            print("[fetch] %s <- %s (%ds) %s" % (word, video_id, duration, title[:40]), flush=True)
            time.sleep(args.pause)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--words", default="all", help="逗号分隔关键词，默认全部 18 词")
    parser.add_argument("--per-word", type=int, default=3, help="每个关键词下载条数")
    parser.add_argument("--search-count", type=int, default=12)
    parser.add_argument("--pause", type=float, default=3.0, help="请求间隔(秒)，避免风控")
    args = parser.parse_args()

    words = KEYWORDS if args.words == "all" else [w for w in args.words.split(",") if w]
    ffmpeg_path = imageio_ffmpeg.get_ffmpeg_exe()
    rows = []
    for word in words:
        _apply_word(word, args, ffmpeg_path, rows)
    os.makedirs(WEB_DIR, exist_ok=True)
    with open(META_PATH, "a", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    print("[fetch] 新增 %d 条，元数据 %s" % (len(rows), META_PATH))


if __name__ == "__main__":
    main()
