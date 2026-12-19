"""用 Qwen3-TTS(0.6B CustomVoice) 合成 18 个关键词的多音色语音。

与 edge-tts 互补：Qwen3-TTS 提供另一套预置音色与韵律，增加正样本说话人多样性。
需在独立环境运行(依赖 qwen-tts/transformers，与主训练环境隔离):
    .venv_tts\\Scripts\\python.exe synth_qwen_tts.py --templates 14

输出: data/tts_qwen/<speaker>/<keyword>_<模板号>.wav + manifest.jsonl
"""
import argparse
import glob
import json
import os

import numpy as np
import soundfile as sf
import torch
from qwen_tts import Qwen3TTSModel

from KWS.task.alarm_kws.config import KEYWORDS, PROJECT_ROOT

# 模板分三类：独立词 / 上下文带动作 / 情绪强调——覆盖远场/喊叫声/紧急求助
TEMPLATES = [
    # 独立词
    "{word}", "{word}！", "{word}啊！",
    # 上下文：动作 + 关键词
    "他要{word}", "你敢{word}", "快{word}", "警察来了，{word}",
    "大家快来看，有人{word}", "你再不停手我就要{word}",
    # 情绪强调/拖音
    "{word}啊啊啊", "你别这样，{word}", "我求求你别{word}",
    # 补充：具体场景
    "救命啊，有人打我，{word}", "住手，不要打了，{word}",
]
CHINESE_SPEAKERS = ["vivian", "serena", "uncle_fu", "dylan", "eric"]
DEFAULT_MODEL = os.path.join(PROJECT_ROOT, "models", "qwen3tts-0.6b-custom")
DEFAULT_OUT = os.path.join(PROJECT_ROOT, "data", "tts_qwen")


def _apply_model(model_dir, device):
    """载入 Qwen3-TTS CustomVoice 模型(CPU 可跑，速度较慢)。"""
    settings = {"device_map": device, "dtype": torch.float32}
    return Qwen3TTSModel.from_pretrained(model_dir, **settings)


def _synthesize(model, text, speaker):
    """合成一句，返回 (float32 波形, 采样率)。"""
    wavs, sample_rate = model.generate_custom_voice(
        text=[text], speaker=[speaker], language=["Chinese"], non_streaming_mode=True
    )
    return np.asarray(wavs[0], dtype=np.float32), int(sample_rate)


def _next_index(out_dir, word):
    """扫描已有文件返回下一个可用模板号，避免覆盖。"""
    existing = glob.glob(os.path.join(out_dir, "%s_*.wav" % word))
    max_idx = -1
    for path in existing:
        try:
            idx = int(os.path.splitext(os.path.basename(path))[0].split("_")[-1])
            max_idx = max(max_idx, idx)
        except ValueError:
            continue
    return max_idx + 1


def _apply_word(model, word, speakers, templates, out_root, manifest):
    """为一个关键词合成所有音色/模板组合，返回条数。"""
    count = 0
    for speaker in speakers:
        out_dir = os.path.join(out_root, speaker)
        os.makedirs(out_dir, exist_ok=True)
        start = _next_index(out_dir, word)
        for i, template in enumerate(templates):
            index = start + i
            text = template.format(word=word)
            try:
                wav, sample_rate = _synthesize(model, text, speaker)
            except Exception as e:
                print("[qwen-tts] 合成失败 %s|%s: %s" % (speaker, text, str(e)[:60]),
                      flush=True)
                continue
            path = os.path.join(out_dir, "%s_%02d.wav" % (word, index))
            sf.write(path, wav, sample_rate)
            manifest.write(json.dumps({
                "wav": path, "keyword": word, "text": text, "spk": "qwen-" + speaker,
                "source": "qwen3-tts", "duration": round(wav.shape[0] / float(sample_rate), 3),
            }, ensure_ascii=False) + "\n")
            manifest.flush()
            count += 1
            print("[qwen-tts] %s | %s | %.2fs (total %d)"
                  % (speaker, text, wav.shape[0] / sample_rate, count), flush=True)
    return count


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--out", default=DEFAULT_OUT)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--words", default="all")
    parser.add_argument("--speakers", type=int, default=5)
    parser.add_argument("--templates", type=int, default=14,
                        help="每个词使用的模板数(最多 %d)" % len(TEMPLATES))
    parser.add_argument("--clear", action="store_true", help="清空旧 manifest 重新写")
    args = parser.parse_args()

    words = KEYWORDS if args.words == "all" else [w for w in args.words.split(",") if w]
    templates = TEMPLATES[: args.templates]

    model = _apply_model(args.model, args.device)
    supported = [name.lower() for name in (model.get_supported_speakers() or [])]
    speakers = [name for name in CHINESE_SPEAKERS if name in supported][: args.speakers]
    if not speakers:
        speakers = supported[: args.speakers]
    print("[qwen-tts] 音色 %d: %s | 模板 %d" % (len(speakers), speakers, len(templates)),
          flush=True)

    os.makedirs(args.out, exist_ok=True)
    manifest_path = os.path.join(args.out, "manifest.jsonl")
    if args.clear and os.path.exists(manifest_path):
        os.remove(manifest_path)

    total = 0
    mode = "w" if args.clear else "a"
    with open(manifest_path, mode, encoding="utf-8", buffering=1) as manifest:
        for word in words:
            word_count = _apply_word(model, word, speakers, templates, args.out, manifest)
            total += word_count
    print("[qwen-tts] 共合成 %d 条 -> %s" % (total, manifest_path), flush=True)


if __name__ == "__main__":
    main()
