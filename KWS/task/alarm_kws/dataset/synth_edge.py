"""用 edge-tts 多音色/多韵律合成 18 个报警盒关键词的正样本。

说话人划分: 训练音色与验收音色互斥，避免评估乐观偏差。
正样本模板包含独立词与带上下文(前缀/语气词)的句子，提升真实连续语音下的召回。
"""
import argparse
import asyncio
import hashlib
import json
import os

import edge_tts
import soundfile as sf
import torch
import torchaudio

from KWS.task.alarm_kws.config import AUDIO, KEYWORDS, TTS_DIR, WORK_DIR
from KWS.task.alarm_kws.label import text_to_units

TRAIN_VOICES = [
    "zh-CN-XiaoxiaoNeural",
    "zh-CN-YunxiNeural",
    "zh-CN-YunjianNeural",
    "zh-CN-YunxiaNeural",
    "zh-CN-YunyangNeural",
    "zh-CN-liaoning-XiaobeiNeural",
    "zh-CN-shaanxi-XiaoniNeural",
]

EVAL_VOICES = [
    "zh-CN-XiaoyiNeural",
    "zh-TW-HsiaoChenNeural",
    "zh-TW-HsiaoYuNeural",
    "zh-TW-YunJheNeural",
]

# 正样本模板：关键词本身 + 高频上下文，覆盖连读、拖音与语气词
TEXT_TEMPLATES = ["{kw}", "{kw}啊", "快{kw}", "快来人啊{kw}"]

RATES = ["-20%", "-10%", "+0%", "+10%", "+20%"]
PITCHES = ["+0Hz", "+20Hz", "+40Hz", "+60Hz"]
VOLUMES = ["+0%", "+30%", "+60%"]


def _positive_texts(keywords):
    """18 个关键词展开为模板文本，去重保序。"""
    texts = []
    for keyword in keywords:
        for template in TEXT_TEMPLATES:
            text = template.format(kw=keyword)
            if text not in texts:
                texts.append(text)
    return texts


def _apply_variants(voice, text, limit):
    """组合语速/音高/音量变体，按 text 稳定截断保证可复现。"""
    variants = []
    for rate in RATES:
        for pitch in PITCHES:
            for volume in VOLUMES:
                variants.append({"rate": rate, "pitch": pitch, "volume": volume})
    digest = int(hashlib.md5((voice + text).encode("utf-8")).hexdigest(), 16)
    start = digest % max(1, len(variants))
    return [variants[(start + i) % len(variants)] for i in range(min(limit, len(variants)))]


def _to_wav_16k(mp3_path, wav_path):
    """24k mp3 -> 16k 单声道 wav。"""
    data, sample_rate = sf.read(mp3_path, dtype="float32")
    wav = torch.from_numpy(data).float().unsqueeze(0)
    wav = torchaudio.functional.resample(wav, sample_rate, AUDIO["sample_rate"])
    sf.write(wav_path, wav.squeeze(0).numpy(), AUDIO["sample_rate"], subtype="PCM_16")


async def _synth_one(semaphore, text, voice, variant, out_path):
    """单条合成，失败重试一次。"""
    async with semaphore:
        for attempt in range(2):
            communicate = edge_tts.Communicate(
                text,
                voice,
                rate=variant["rate"],
                pitch=variant["pitch"],
                volume=variant["volume"],
            )
            tmp_path = out_path + ".mp3"
            try:
                await communicate.save(tmp_path)
                _to_wav_16k(tmp_path, out_path)
                os.remove(tmp_path)
                return True
            except Exception:
                if attempt == 1:
                    return False
        return False


def _apply_split(split_name, voices, texts, per_text_limit):
    """批量合成一个 split 并写出 manifest(含关键词标签 keyword 字段)。"""
    output_dir = os.path.join(TTS_DIR, split_name)
    os.makedirs(output_dir, exist_ok=True)
    manifest_path = os.path.join(WORK_DIR, "tts_%s.jsonl" % split_name)
    os.makedirs(WORK_DIR, exist_ok=True)

    async def runner():
        semaphore = asyncio.Semaphore(8)
        tasks, records = [], []
        for voice in voices:
            voice_dir = os.path.join(output_dir, voice)
            os.makedirs(voice_dir, exist_ok=True)
            for text in texts:
                for index, variant in enumerate(_apply_variants(voice, text, per_text_limit)):
                    name = "%s_%02d.wav" % (hashlib.md5(text.encode("utf-8")).hexdigest()[:8], index)
                    out_path = os.path.join(voice_dir, name)
                    records.append({
                        "wav": out_path,
                        "text": text,
                        "voice": voice,
                        "keyword": _match_keyword(text),
                    })
                    tasks.append(_synth_one(semaphore, text, voice, variant, out_path))
        return records, await asyncio.gather(*tasks)

    records, results = asyncio.run(runner())
    kept = [record for record, ok in zip(records, results) if ok]
    with open(manifest_path, "w", encoding="utf-8") as handle:
        for record in kept:
            record["units"] = text_to_units(record["text"])
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")
    print("[tts] %s 生成 %d/%d 条 -> %s" % (split_name, len(kept), len(records), manifest_path))


def _match_keyword(text):
    """文本命中的关键词(模板都包含关键词)，用于逐词评估。"""
    for keyword in KEYWORDS:
        if keyword in text:
            return keyword
    return ""


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--limit", type=int, default=12, help="每个音色每条文本的韵律变体数")
    parser.add_argument("--splits", default="all", help="all 或 train_pos,eval_pos")
    args = parser.parse_args()
    selected = {"train_pos", "eval_pos"}
    if args.splits != "all":
        selected = {name.strip() for name in args.splits.split(",")}
    texts = _positive_texts(KEYWORDS)
    print("[tts] 关键词 %d 个, 模板文本 %d 条" % (len(KEYWORDS), len(texts)))
    if "train_pos" in selected:
        _apply_split("train_pos", TRAIN_VOICES, texts, args.limit)
    if "eval_pos" in selected:
        _apply_split("eval_pos", EVAL_VOICES, texts, args.limit)


if __name__ == "__main__":
    main()
