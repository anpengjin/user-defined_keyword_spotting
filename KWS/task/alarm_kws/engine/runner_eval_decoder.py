"""对比两种解码器：本项目 keyword-filler Viterbi vs KWStreamingSearch 的 CTC-FSD。

参数全部来自 config/eval_decoder.yaml（load_config 读取），解码/标定逻辑与原 eval_kws_cmp.py 一致。
同一 ckpt、同一远场仿真、同一负样本块，各自按整机 FA24 预算标定阈值后比较召回。
为省时间，每个块只做一次 GPU 前向，再用两种解码器分别打分。
"""
import json
import os
import random

import numpy as np
import torch

from KWS.task.alarm_kws.config import (
    CMVN_PATH,
    FEATURE_DIR,
    KEYWORDS,
    PROJECT_ROOT,
    RUN_DIR,
    load_config,
)
from KWS.task.alarm_kws.dataset.data import (
    load_cmvn,
    load_index,
    load_noise_bank,
    normalize,
    read_item_mel,
)
from KWS.task.alarm_kws.engine.runner_eval_far import (
    MIN_GAP_FRAMES,
    PEAK_THRESHOLD,
    RunnerEvalFar,
)
from KWS.task.alarm_kws.search.decode_keyword import KeywordBank, pick_peaks
from KWS.task.alarm_kws.search.kws_stream_search import StreamSearchBank
from KWS.task.alarm_kws.label import keyword_to_units, units_to_ids


class RunnerEvalDecoder:
    """同一 ckpt 上对比 keyword-filler 与 CTC-FSD 两种解码器的召回。"""

    def __init__(self, config):
        self.config = config
        # 键名与原 argparse 的 dest 一一对应，默认值沿用原代码(--ckpt 原为必填，这里取 README 常用 ckpt)
        self.ckpt = config.get("ckpt", "run/ctc_small_base425.pt")
        self.neg_limit = int(config.get("neg_limit", 0))
        self.pos_limit = int(config.get("pos_limit", 0))
        self.targets = [float(value) for value in config.get("targets", [5])]
        self.seed = int(config.get("seed", 2026))
        self.bonus = float(config.get("bonus", 3.5))

    @staticmethod
    def _collect_both(model, banks, device, cmvn, records, limit, seed, noise_bank):
        """负样本一次前向，返回 {名称: (峰值列表, 帧列表)} 与总时长。"""
        rng = random.Random(seed)
        names = list(banks)
        values = {name: [[] for _ in KEYWORDS] for name in names}
        frames = {name: [[] for _ in KEYWORDS] for name in names}
        offset = 0
        for block_index, block in enumerate(RunnerEvalFar._iter_negative_blocks(records, limit)):
            mels = []
            for record in block:
                mel = read_item_mel("eval_neg", record)
                mel = normalize(torch.from_numpy(
                    RunnerEvalFar._simulate_mel(mel, rng, noise_bank)), cmvn).numpy()
                mels.append(mel)
            probs = RunnerEvalFar._forward(model, device, mels)
            block_frames = sum(p.shape[0] for p in probs)
            stream = np.concatenate(probs, axis=0)
            for name, bank in banks.items():
                confidence = bank.score(stream)
                for index in range(len(KEYWORDS)):
                    peaks = pick_peaks(confidence[index], PEAK_THRESHOLD, MIN_GAP_FRAMES)
                    values[name][index].extend(confidence[index][peaks].tolist())
                    frames[name][index].extend((peaks + offset).tolist())
            offset += block_frames
            if device.type == "cuda":
                torch.cuda.empty_cache()
            if block_index % 5 == 0:
                print("[neg] 块 %d: 累计 %.1f 小时" % (block_index, offset / 360000.0), flush=True)
        return values, frames, offset / 360000.0

    @staticmethod
    def _collect_positive_both(model, banks, device, cmvn, limit, noise_bank):
        """正样本一次前向，返回 {名称: 分数矩阵[N,K]} 与标签。"""
        records = load_index("eval_pos", limit)
        rng = random.Random(2027)
        mels = []
        for record in records:
            mel = read_item_mel("eval_pos", record)
            mel = normalize(torch.from_numpy(
                RunnerEvalFar._simulate_mel(mel, rng, noise_bank)), cmvn).numpy()
            mels.append(mel)
        probs = RunnerEvalFar._forward(model, device, mels)
        scores = {name: np.zeros((len(records), len(KEYWORDS)), dtype=np.float32) for name in banks}
        for index, log_probs in enumerate(probs):
            for name, bank in banks.items():
                scores[name][index] = bank.score(log_probs).max(axis=1)
        labels = np.array(
            [KEYWORDS.index(record["keyword"]) if record.get("keyword") in KEYWORDS else -1
             for record in records]
        )
        return scores, labels

    @staticmethod
    def _summary(neg_values, hours, pos_scores, pos_labels, target):
        """按整机 FA24 预算标定阈值，返回平均召回。"""
        budget = target / len(KEYWORDS) * hours / 24.0
        thresholds = [RunnerEvalFar._threshold_for_budget(v, budget) for v in neg_values]
        recalls = []
        for index in range(len(KEYWORDS)):
            positives = pos_scores[pos_labels == index, index]
            if positives.size:
                recalls.append(float((positives >= thresholds[index]).mean()))
        return float(np.nanmean(recalls))

    def run(self):
        """两种解码器各跑一遍负/正样本打分，输出对照表与 JSON 汇总。"""
        random.seed(self.seed)
        np.random.seed(self.seed)
        if not os.path.exists(os.path.join(FEATURE_DIR, "eval_neg", "index.jsonl")):
            raise SystemExit("缺少负样本特征包")

        ckpt_path = self.ckpt
        if not os.path.isabs(ckpt_path):
            ckpt_path = os.path.join(PROJECT_ROOT, ckpt_path)
        model, vocab, device = RunnerEvalFar._apply_model(ckpt_path)
        cmvn = load_cmvn(CMVN_PATH)
        noise_bank = load_noise_bank()
        keyword_ids = [units_to_ids(keyword_to_units(word), vocab) for word in KEYWORDS]
        banks = {
            "keyword-filler(ours)": KeywordBank(keyword_ids),
            "kws-fsd(X-LANCE)": StreamSearchBank(keyword_ids, bonus=self.bonus),
        }
        records = load_index("eval_neg", self.neg_limit)
        targets = self.targets

        neg_values, neg_frames, hours = self._collect_both(
            model, banks, device, cmvn, records, self.neg_limit, self.seed, noise_bank
        )
        pos_scores, pos_labels = self._collect_positive_both(
            model, banks, device, cmvn, self.pos_limit, noise_bank
        )
        print("[eval] 正样本 %d 条, 负样本时长 %.1f h" % (len(pos_labels), hours), flush=True)

        summary = {}
        for name in banks:
            print("\n" + "=" * 72)
            print("[decoder] %s" % name)
            RunnerEvalFar._apply_report(neg_values[name], neg_frames[name], hours,
                                        pos_scores[name], pos_labels, targets)
            for target in targets:
                summary.setdefault(name, {})["FA24<=%.0f" % target] = round(
                    self._summary(neg_values[name], hours, pos_scores[name], pos_labels, target), 4
                )

        print("\n=== 汇总 ===")
        for name, values in summary.items():
            for key, value in values.items():
                print("%-22s %-10s 平均召回 %.3f" % (name, key, value))
        out = os.path.join(
            RUN_DIR, "decoder_cmp_%s.json" % os.path.splitext(os.path.basename(ckpt_path))[0]
        )
        with open(out, "w", encoding="utf-8") as handle:
            json.dump({"ckpt": self.ckpt, "neg_limit": self.neg_limit, "pos_limit": self.pos_limit,
                       "hours": round(hours, 3), "summary": summary}, handle,
                      ensure_ascii=False, indent=2)
        print("[out] %s" % out, flush=True)


def main():
    RunnerEvalDecoder(load_config("eval_decoder")).run()


if __name__ == "__main__":
    main()
