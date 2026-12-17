"""临时性能剖析：mel 仿真 / 前向 / Viterbi 各阶段耗时。"""
import random
import time

import numpy as np
import torch

from config import CKPT_PATH, CMVN_PATH, KEYWORDS, VOCAB_PATH
from dataset import load_cmvn, load_index, load_noise_bank, normalize, read_item_mel
from decode_keyword import KeywordBank
from eval_far import _apply_model, _forward, _simulate_mel
from pinyin_units import keyword_to_units, load_vocab, units_to_ids


def main():
    model, vocab, device = _apply_model(CKPT_PATH)
    cmvn = load_cmvn(CMVN_PATH)
    noise = load_noise_bank()
    records = load_index("eval_neg", 200)
    rng = random.Random(0)

    started = time.time()
    mels = []
    for record in records:
        mel = read_item_mel("eval_neg", record)
        mel = normalize(torch.from_numpy(_simulate_mel(mel, rng, noise)), cmvn).numpy()
        mels.append(mel)
    f1 = time.time()
    probs = _forward(model, device, mels)
    f2 = time.time()

    bank = KeywordBank([units_to_ids(keyword_to_units(w), vocab) for w in KEYWORDS])
    bank.score(np.concatenate(probs, axis=0))
    f3 = time.time()
    bank.score(np.concatenate(probs, axis=0))
    f4 = time.time()

    with torch.cuda.amp.autocast(enabled=device.type == "cuda"):
        probs = _forward(model, device, mels)
    f5 = time.time()

    frames = sum(mel.shape[0] for mel in mels)
    print("records=%d frames=%d" % (len(records), frames))
    print("mel+io %.2fs | forward %.2fs | viterbi %.2fs | viterbi2 %.2fs | fp16 forward %.2fs"
          % (f1 - started, f2 - f1, f3 - f2, f4 - f3, f5 - f4))


if __name__ == "__main__":
    main()
