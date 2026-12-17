"""批量下载 raw_meta 里所有视频的 YouTube 自动字幕（zh-HK/zh-Hans/zh-Hant）。

字幕下载秒级完成，比 ASR 转写快 60x+。下完直接喂 mine_web_via_subs.py。
"""
import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

import yt_dlp
from config import PROJECT_ROOT

RAW_META = os.path.join(PROJECT_ROOT, "data", "web", "raw_meta.jsonl")
SUBS_DIR = os.path.join(PROJECT_ROOT, "data", "web", "subs")
os.makedirs(SUBS_DIR, exist_ok=True)

rows = [json.loads(l) for l in open(RAW_META, encoding="utf-8")]
print("[subs] total videos:", len(rows), flush=True)

ok, skip, miss = 0, 0, 0
for idx, r in enumerate(rows):
    vid = r["video"]
    existing = [f for f in os.listdir(SUBS_DIR)
                if f.startswith(vid + ".") and f.endswith(".vtt")]
    if existing:
        skip += 1
        continue
    got = False
    for lang in ["zh-HK", "zh-Hans", "zh-Hant", "zh"]:
        opts = {
            "quiet": True, "no_warnings": True, "skip_download": True,
            "writesubtitles": True, "writeautomaticsub": True,
            "subtitleslangs": [lang], "subtitlesformat": "vtt",
            "outtmpl": os.path.join(SUBS_DIR, vid + ".%(ext)s"),
        }
        try:
            with yt_dlp.YoutubeDL(opts) as ydl:
                ydl.download(["https://www.youtube.com/watch?v=" + vid])
            found = [f for f in os.listdir(SUBS_DIR)
                     if f.startswith(vid + ".") and f.endswith(".vtt")]
            if found:
                ok += 1
                got = True
                if (idx + 1) % 10 == 0:
                    print("[subs] %d/%d ok=%d skip=%d miss=%d"
                          % (idx + 1, len(rows), ok, skip, miss), flush=True)
                break
        except Exception:
            continue
    if not got:
        miss += 1
        print("[subs] %s 无字幕" % vid, flush=True)

print("[subs] done: ok=%d skip=%d miss=%d (total=%d)"
      % (ok, skip, miss, len(rows)), flush=True)
