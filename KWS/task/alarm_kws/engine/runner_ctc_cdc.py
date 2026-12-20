"""CDC-KWS（arch=small_cdc）：训练（CTC + 辅助头 ICTC）+ 推理（双流余弦一致性融合）合在一个 Runner 里。

论文: Streaming Keyword Spotting Boosted by Cross-layer Discrimination Consistency
      https://arxiv.org/abs/2412.12635  (KWStreamingSearch/fusion_strategy.py cdc_vanilla)

train 段沿用原 train.yaml 的参数，跑 RunnerCtcBaseline 的训练循环（aux_weight 默认 0.3）；
infer 段做辅助头(ICTC) + 最终层(CTC) 双流打分，融合公式:
    fused_t = (ctc_t + cos(window))/2，window = [t-l_his, t+l_fut] 帧，
    cos 为两流在该窗口内激活序列的余弦相似度。

参数统一来自 config/kws_ctc_cdc.yaml（load_config 读取）：
    python -m KWS.task.alarm_kws.engine.runner_ctc_cdc train|infer
"""
import json
import os
import random
import sys

import numpy as np
import torch

from KWS.task.alarm_kws.config import CMVN_PATH, FEATURE_DIR, KEYWORDS, RUN_DIR, load_config
from KWS.task.alarm_kws.dataset.data import (
    load_cmvn,
    load_index,
    load_noise_bank,
    normalize,
    read_item_mel,
)
from KWS.task.alarm_kws.engine.runner_ctc_baseline import (
    MIN_GAP_FRAMES,
    PEAK_THRESHOLD,
    RunnerCtcBaseline,
    _apply_model,
    _apply_report,
    _iter_negative_blocks,
    _simulate_mel,
    _threshold_for_budget,
)
from KWS.task.alarm_kws.label import keyword_to_units, units_to_ids
from KWS.task.alarm_kws.search.decode_keyword import KeywordBank, pick_peaks
from KWS.task.alarm_kws.search.kws_stream_search import StreamSearchBank


class RunnerCtcCdc(RunnerCtcBaseline):
    """CDC-KWS（arch=small_cdc）：训练（CTC + 辅助头 ICTC）与双流融合推理合在一个类里。"""

    def __init__(self, config):
        super().__init__(config)
        self.names = ["keyword-filler(ours)", "kws-fsd(X-LANCE)", "cdc-fusion(X-LANCE)"]

    def _apply_train_defaults(self):
        """补齐 CDC 训练默认值：arch=small_cdc、aux_weight=0.3（YAML 显式值优先）。"""
        self.train_cfg.setdefault("arch", "small_cdc")
        self.train_cfg.setdefault("aux_weight", 0.3)

    def train(self):
        """按 train 段参数训练 CDC 模型：直接走父类的训练循环（含辅助头损失）。"""
        super().train()

    # --- 以下为推理侧（原 runner_eval_cdc.py 的双流打分 + 余弦融合 + FA24 标定）---

    def _apply_infer_args(self):
        """把 infer 段的键取成属性：父类字段 + CDC 一致性滑窗的 l_his / l_fut。"""
        super()._apply_infer_args()
        self.l_his = int(self.infer_cfg.get("l_his", 0))
        self.l_fut = int(self.infer_cfg.get("l_fut", 30))

    def _forward_aux(self, model, device, mels, batch_size=64):
        """批量前向，返回 (最终层 log_probs 列表, 辅助头 log_probs 列表)。"""
        lengths = [mel.shape[0] for mel in mels]
        order = np.argsort(lengths)
        finals = [None] * len(mels)
        auxes = [None] * len(mels)
        for start in range(0, len(order), batch_size):
            indices = order[start:start + batch_size]
            chunk = [mels[index] for index in indices]
            max_len = max(mel.shape[0] for mel in chunk)
            padded = torch.zeros(len(chunk), max_len, chunk[0].shape[1])
            for row, mel in enumerate(chunk):
                padded[row, :mel.shape[0]] = torch.from_numpy(mel)
            with torch.no_grad(), torch.cuda.amp.autocast(enabled=device.type == "cuda"):
                logits, aux_logits = model(padded.to(device), with_aux=True)
                final_probs = logits.float().log_softmax(dim=-1).cpu().numpy()
                aux_probs = aux_logits.float().log_softmax(dim=-1).cpu().numpy()
            out_lengths = model.logits_lengths(torch.tensor([mel.shape[0] for mel in chunk]))
            for row, index in enumerate(indices):
                keep = int(out_lengths[row])
                finals[index] = final_probs[row, :keep]
                auxes[index] = aux_probs[row, :keep]
        return finals, auxes

    def _window_cosine(self, final, aux, l_his=0, l_fut=30):
        """逐帧滑动窗口余弦相似度(两流激活序列)。"""
        frames = final.shape[0]
        if frames == 0:
            return final
        pad_final = np.concatenate([[0.0], np.cumsum(final)])
        pad_aux = np.concatenate([[0.0], np.cumsum(aux)])
        pad_ff = np.concatenate([[0.0], np.cumsum(final * final)])
        pad_aa = np.concatenate([[0.0], np.cumsum(aux * aux)])
        pad_fa = np.concatenate([[0.0], np.cumsum(final * aux)])
        index = np.arange(frames)
        left = np.maximum(0, index - l_his)
        right = np.minimum(frames, index + l_fut + 1)
        dot = pad_fa[right] - pad_fa[left]
        norm_f = np.sqrt(np.maximum(pad_ff[right] - pad_ff[left], 1e-12))
        norm_a = np.sqrt(np.maximum(pad_aa[right] - pad_aa[left], 1e-12))
        return dot / (norm_f * norm_a + 1e-10)

    def _score_streams(self, filler, fsd, stream_final, stream_aux):
        """返回 {名称: 置信度[K, T]}：填充、FSD、CDC 融合。"""
        final_filler = filler.score(stream_final)
        final_fsd = fsd.score(stream_final)
        aux_fsd = fsd.score(stream_aux)
        fused = np.empty_like(final_fsd)
        for index in range(final_fsd.shape[0]):
            cos = self._window_cosine(final_fsd[index], aux_fsd[index])
            fused[index] = (final_fsd[index] + cos) / 2.0
        return {
            "keyword-filler(ours)": final_filler,
            "kws-fsd(X-LANCE)": final_fsd,
            "cdc-fusion(X-LANCE)": fused,
        }

    def _collect_negative(self, model, device, cmvn, noise_bank, filler, fsd, records):
        """负样本流上的三流峰值(值/帧号)与总时长。"""
        rng = random.Random(self.seed)
        values = {name: [[] for _ in KEYWORDS] for name in self.names}
        frames = {name: [[] for _ in KEYWORDS] for name in self.names}
        offset = 0
        for block_index, block in enumerate(_iter_negative_blocks(records, self.neg_limit)):
            mels = []
            for record in block:
                mel = read_item_mel("eval_neg", record)
                mel = normalize(torch.from_numpy(_simulate_mel(mel, rng, noise_bank)), cmvn).numpy()
                mels.append(mel)
            finals, auxes = self._forward_aux(model, device, mels)
            block_frames = sum(item.shape[0] for item in finals)
            scores = self._score_streams(filler, fsd,
                                         np.concatenate(finals, axis=0),
                                         np.concatenate(auxes, axis=0))
            for name, confidence in scores.items():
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

    def _collect_positive(self, model, device, cmvn, noise_bank, filler, fsd):
        """正样本每条取逐关键词最高分，返回 ({流名: 分数[N,K]}, 标签索引[N])。"""
        records = load_index("eval_pos", self.pos_limit)
        rng = random.Random(2027)
        mels = []
        for record in records:
            mel = read_item_mel("eval_pos", record)
            mel = normalize(torch.from_numpy(_simulate_mel(mel, rng, noise_bank)), cmvn).numpy()
            mels.append(mel)
        finals, auxes = self._forward_aux(model, device, mels)
        scores_all = {name: np.zeros((len(records), len(KEYWORDS)), dtype=np.float32)
                      for name in self.names}
        for index in range(len(records)):
            scores = self._score_streams(filler, fsd, finals[index], auxes[index])
            for name, confidence in scores.items():
                scores_all[name][index] = confidence.max(axis=1)
        labels = np.array(
            [KEYWORDS.index(record["keyword"]) if record.get("keyword") in KEYWORDS else -1
             for record in records]
        )
        return scores_all, labels

    def _apply_summary(self, values, frames, hours, pos_scores, pos_labels):
        """逐流打印召回/误唤醒表，收集各 FA24 目标下的平均召回。"""
        summary = {}
        for name in self.names:
            print("\n" + "=" * 72)
            print("[decoder] %s" % name)
            _apply_report(values[name], frames[name], hours, pos_scores[name], pos_labels,
                          self.targets)
            for target in self.targets:
                budget = target / len(KEYWORDS) * hours / 24.0
                thresholds = [_threshold_for_budget(v, budget) for v in values[name]]
                recalls = [
                    float((pos_scores[name][pos_labels == index, index] >= thresholds[index]).mean())
                    for index in range(len(KEYWORDS))
                    if pos_scores[name][pos_labels == index, index].size
                ]
                summary.setdefault(name, {})["FA24<=%.0f" % target] = round(
                    float(np.nanmean(recalls)), 4
                )
        return summary

    def _apply_dump(self, hours, summary):
        """把配置与汇总写进 run/cdc_cmp_<ckpt>.json。"""
        out = os.path.join(RUN_DIR, "cdc_cmp_%s.json"
                           % os.path.splitext(os.path.basename(self.ckpt))[0])
        with open(out, "w", encoding="utf-8") as handle:
            json.dump({"ckpt": self.ckpt, "neg_limit": self.neg_limit,
                       "pos_limit": self.pos_limit,
                       "l_his": self.l_his, "l_fut": self.l_fut,
                       "hours": round(hours, 3), "summary": summary}, handle,
                      ensure_ascii=False, indent=2)
        print("[out] %s" % out, flush=True)

    def infer(self):
        """按 infer 段参数跑完整评估：负样本峰值收集 -> 正样本打分 -> 逐流标定与汇总。"""
        self._apply_infer_args()
        random.seed(self.seed)
        np.random.seed(self.seed)
        if not os.path.exists(os.path.join(FEATURE_DIR, "eval_neg", "index.jsonl")):
            raise SystemExit("缺少负样本特征包")

        model, vocab, device = _apply_model(self.ckpt)
        if model.aux_fc is None:
            raise SystemExit("该 ckpt 没有辅助头，请用 arch=small_cdc 训练的模型")
        cmvn = load_cmvn(CMVN_PATH)
        noise_bank = load_noise_bank()
        keyword_ids = [units_to_ids(keyword_to_units(word), vocab) for word in KEYWORDS]
        filler = KeywordBank(keyword_ids)
        fsd = StreamSearchBank(keyword_ids)
        records = load_index("eval_neg", self.neg_limit)

        values, frames, hours = self._collect_negative(
            model, device, cmvn, noise_bank, filler, fsd, records
        )
        pos_scores, pos_labels = self._collect_positive(
            model, device, cmvn, noise_bank, filler, fsd
        )
        print("[eval] 正样本 %d 条, 负样本时长 %.1f h" % (len(pos_labels), hours), flush=True)

        summary = self._apply_summary(values, frames, hours, pos_scores, pos_labels)
        print("\n=== 汇总 ===")
        for name, items in summary.items():
            for key, value in items.items():
                print("%-22s %-10s 平均召回 %.3f" % (name, key, value))
        self._apply_dump(hours, summary)


RUNNER = RunnerCtcCdc  # 供 KWS/train.py 统一入口按 --engine 分发


def main():
    if len(sys.argv) < 2 or sys.argv[1] not in ("train", "infer"):
        print("用法: python -m KWS.task.alarm_kws.engine.runner_ctc_cdc {train|infer}")
        raise SystemExit(2)
    runner = RunnerCtcCdc(load_config("kws_ctc_cdc"))
    if sys.argv[1] == "train":
        runner.train()
    else:
        runner.infer()


if __name__ == "__main__":
    main()
