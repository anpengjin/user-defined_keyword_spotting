"""把 Qwen3-TTS 合成与网络真实正样本并入训练语料清单。

输出 data/work/tts_extra_train.jsonl，字段与 tts_train_pos.jsonl 对齐
(wav, voice, units, keyword, text)，供 prepare_corpus --stage train 合并。
"""
import argparse
import json
import os

from KWS.task.alarm_kws.config import PROJECT_ROOT, VOCAB_PATH, WORK_DIR
from KWS.task.alarm_kws.label import load_vocab, text_to_units, units_to_ids

QWEN_MANIFEST = os.path.join(PROJECT_ROOT, "data", "tts_qwen", "manifest.jsonl")
WEB_MANIFEST = os.path.join(PROJECT_ROOT, "data", "web", "manifest_pos.jsonl")
OUT_PATH = os.path.join(WORK_DIR, "tts_extra_train.jsonl")


def _iter_qwen(path):
    """Qwen3-TTS 合成样本 -> (wav, 说话人, 文本, 关键词)。"""
    with open(path, encoding="utf-8") as handle:
        for line in handle:
            item = json.loads(line)
            yield item["wav"], item.get("spk", "qwen"), item["text"], item.get("keyword", "")


def _iter_web(path):
    """网络真实片段 -> (wav, 说话人, 文本, 关键词)。"""
    with open(path, encoding="utf-8") as handle:
        for line in handle:
            item = json.loads(line)
            yield item["wav"], "web-" + str(item.get("video", "0")), item["text"], item.get("keyword", "")


def _apply_source(source, writer, vocab, stats):
    """处理一个来源文件，写入合法样本。"""
    if not os.path.exists(source):
        print("[extra] 跳过不存在的 %s" % source)
        return
    reader = _iter_qwen if source == QWEN_MANIFEST else _iter_web
    for wav, speaker, text, keyword in reader(source):
        stats["candidate"] += 1
        units = text_to_units(text)
        if len(units_to_ids(units, vocab)) < 4:
            stats["dropped"] += 1
            continue
        writer.write(json.dumps({
            "wav": wav, "voice": speaker, "units": units,
            "keyword": keyword, "text": text,
        }, ensure_ascii=False) + "\n")
        stats["kept"] += 1


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", default=OUT_PATH)
    args = parser.parse_args()
    vocab = load_vocab(VOCAB_PATH)
    stats = {"candidate": 0, "kept": 0, "dropped": 0}
    with open(args.out, "w", encoding="utf-8") as writer:
        _apply_source(QWEN_MANIFEST, writer, vocab, stats)
        _apply_source(WEB_MANIFEST, writer, vocab, stats)
    print("[extra] 候选 %d，写入 %d，丢弃 %d -> %s"
          % (stats["candidate"], stats["kept"], stats["dropped"], args.out))


if __name__ == "__main__":
    main()
