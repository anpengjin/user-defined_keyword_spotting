"""中文文本 -> 声韵母(带调) 单元序列，以及关键词单元的解析。

单元设计:
    声母 21 个 (b p m f d t n l g k h j q x zh ch sh r z c s)
    韵母 + 声调 1~5 -> 单元名形如 "iu4" / "ing4" / "a5"
    CTC blank 记为 id 0
关键词即一段单元序列，例如 "救命" -> ["j", "iu4", "m", "ing4"]。
"""
import json
import os

from pypinyin import Style, lazy_pinyin

INITIALS = [
    "b", "p", "m", "f", "d", "t", "n", "l", "g", "k", "h",
    "j", "q", "x", "zh", "ch", "sh", "r", "z", "c", "s",
]

# pypinyin 可能输出多种等价写法，统一成一套规范韵母
FINAL_CANON = {
    "iou": "iu",
    "uei": "ui",
    "uen": "un",
    "v": "v",
    "ve": "ve",
    "van": "van",
    "vn": "vn",
    "er": "er",
}


def _split_char(char):
    """把单个汉字拆成 (声母, 韵母, 声调)；非汉字返回 None。"""
    parts = lazy_pinyin(
        char,
        style=Style.INITIALS,
        strict=False,
        neutral_tone_with_five=True,
    )
    finals = lazy_pinyin(char, style=Style.FINALS, strict=False)
    tones = lazy_pinyin(char, style=Style.TONE3, neutral_tone_with_five=True)
    if not parts or not finals or not tones:
        return None
    initial = parts[0]
    final = finals[0]
    tone_text = tones[0]
    if not final.isalpha():
        return None
    tone = tone_text[-1] if tone_text[-1].isdigit() else "5"
    final = FINAL_CANON.get(final, final)
    initial = initial if initial in INITIALS else ""
    return initial, final, tone


def text_to_units(text):
    """整句文本转单元序列，跳过非汉字与空白。"""
    units = []
    for char in text:
        if char.isspace() or char in "，。！？、；：“”‘’（）《》…—,.!?;:\"'()":
            continue
        piece = _split_char(char)
        if piece is None:
            continue
        initial, final, tone = piece
        if initial:
            units.append(initial)
        units.append(final + tone)
    return units


def keyword_to_units(keyword):
    """关键词文本 -> 单元序列(用于解码时的关键词-填充搜索)。"""
    units = text_to_units(keyword)
    if not units:
        raise ValueError("关键词无法转换为拼音单元: %r" % keyword)
    return units


def build_vocab(unit_counter, min_count=50, extra_units=None):
    """按出现频次过滤单元，返回 {unit: id}，blank 恒为 0。"""
    kept = [unit for unit, count in unit_counter.items() if count >= min_count]
    if extra_units:
        for unit in extra_units:
            if unit not in kept:
                kept.append(unit)
    kept.sort()
    vocab = {"<blank>": 0}
    for index, unit in enumerate(kept, start=1):
        vocab[unit] = index
    return vocab


def save_vocab(vocab, path):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as handle:
        json.dump(vocab, handle, ensure_ascii=False, indent=2)


def load_vocab(path):
    with open(path, "r", encoding="utf-8") as handle:
        return json.load(handle)


def units_to_ids(units, vocab, unk_id=None):
    """单元序列映射为 id，未知单元用 unk_id(缺省则丢弃)。"""
    ids = []
    for unit in units:
        index = vocab.get(unit)
        if index is None:
            if unk_id is not None:
                ids.append(unk_id)
            continue
        ids.append(index)
    return ids
