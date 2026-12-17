"""测试：长音频 60s 分段转写再合并（纯 Python 切音频，不依赖 ffmpeg）。"""
import json
import os
import sys
import tempfile
import time

import numpy as np
import soundfile as sf
from faster_whisper import WhisperModel

SEG_SEC = 60
manifest_path = sys.argv[1] if len(sys.argv) > 1 else sys.exit("need manifest")

row = json.loads(open(manifest_path, encoding="utf-8").readline())
wav_path = row["wav"]
dur = row["duration"]
print("[test] %s dur=%ss wav=%s" % (row["video"], dur, os.path.exists(wav_path)))

# 纯 numpy 分段（读一次，存 RAM）
data, sr = sf.read(wav_path, dtype="float32")
if data.ndim > 1:
    data = data.mean(axis=1)
seg_dir = tempfile.mkdtemp(prefix="mine_seg_")
n = (dur + SEG_SEC - 1) // SEG_SEC
paths = []
for i in range(n):
    start = i * SEG_SEC * sr
    end = min(len(data), (i + 1) * SEG_SEC * sr)
    if start >= len(data):
        break
    out = os.path.join(seg_dir, "seg%02d.wav" % i)
    sf.write(out, data[start:end], sr)
    paths.append(out)
del data
print("segments:", len(paths))

model = WhisperModel("small", device="cpu", compute_type="int8", cpu_threads=2)
all_segs = []
t0 = time.time()
for i, p in enumerate(paths):
    t1 = time.time()
    segs, _ = model.transcribe(p, language="zh", vad_filter=False, beam_size=1)
    segs = list(segs)
    for s in segs:
        s.start += i * SEG_SEC
        s.end += i * SEG_SEC
    all_segs.extend(segs)
    t2 = time.time()
    first = segs[0].text.strip()[:40] if segs else "(empty)"
    print("  seg%02d: %.1fs -> %d segs, first=%s" % (i, t2 - t1, len(segs), first))

print("[test] total %.1fs, %d segments" % (time.time() - t0, len(all_segs)))
