"""带断点续传的 HF 单文件下载(绕开 huggingface_hub 的元数据校验问题)。"""
import os
import time

import requests

BASE = "https://huggingface.co/Qwen/Qwen3-TTS-12Hz-0.6B-CustomVoice/resolve/main/"
OUT = r"d:\learning\audio_sed_detection\train\kws\models\qwen3tts-0.6b-custom"


def _download(name):
    """续传下载一个文件，返回本地大小。"""
    url = BASE + name + "?download=true"
    path = os.path.join(OUT, name)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    total = 0
    for _attempt in range(30):
        pos = os.path.getsize(path) if os.path.exists(path) else 0
        headers = {"Range": "bytes=%d-" % pos} if pos else {}
        try:
            with requests.get(url, headers=headers, stream=True, timeout=60) as resp:
                if resp.status_code not in (200, 206):
                    print("[dl] %s status %d" % (name, resp.status_code), flush=True)
                    time.sleep(5)
                    continue
                total = int(resp.headers.get("content-length", 0)) + (pos if pos else 0)
                with open(path, "ab" if pos else "wb") as handle:
                    for chunk in resp.iter_content(1024 * 1024):
                        handle.write(chunk)
        except Exception as error:
            print("[dl] %s 中断 %s，续传" % (name, type(error).__name__), flush=True)
            time.sleep(3)
            continue
        size = os.path.getsize(path)
        print("[dl] %s %.1f/%.1f MB" % (name, size / 1e6, total / 1e6), flush=True)
        if total and size >= total:
            break
    return os.path.getsize(path) if os.path.exists(path) else 0


if __name__ == "__main__":
    for filename in ["model.safetensors", "speech_tokenizer/model.safetensors"]:
        print("[dl] 完成 %s -> %d bytes" % (filename, _download(filename)), flush=True)
