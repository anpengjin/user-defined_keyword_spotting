"""Transducer（CTC+RNN-T，MFS 融合）：训练与三流推理合在一个 Runner 里。

train 段沿用原 train.yaml 的参数，跑父类 RunnerCtcBaseline 的训练循环（CTC + RNN-T 联合损失，
默认冻结 CTC 主干只训 Transducer 分支）。

infer 段在同一 ckpt 上按 streams 列表输出三条打分流（解码取自
https://github.com/x-lance/kwstreamingsearch 的 MFSStreamingSearch）：
  ctc    - CTC 帧同步关键词搜索(与 CTC 基线完全一致)
  rnnt   - Transducer 分支 RNNTStreamingSearch 的 numba 复现
  fusion - equ-dom 融合((ctc + rnnt) / 2)

论文: TDT-KWS (arXiv:2403.13332) / MFA-KWS (arXiv:2412.12635)
正/负样本与 CTC 基线相同(mel 域远场仿真)，阈值按整机 FA24 预算逐词标定，
因此三者的召回率可直接与基线比较。

参数统一来自 config/kws_rnnt_mfs.yaml（load_config 读取）：
    python -m KWS.task.alarm_kws.engine.runner_rnnt_mfs train|infer
"""
import json
import os
import random
import sys

import numpy as np
import torch

from KWS.task.alarm_kws.config import (
    AUDIO,
    CMVN_PATH,
    FEATURE_DIR,
    KEYWORDS,
    MODEL_VARIANTS,
    PROJECT_ROOT,
    RUN_DIR,
    VOCAB_PATH,
    load_config,
)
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
)
from KWS.task.alarm_kws.label import keyword_to_units, load_vocab, units_to_ids
from KWS.task.alarm_kws.search.decode_keyword import KeywordBank, pick_peaks
from KWS.task.alarm_kws.search.trans_search import score_keywords
from KWS.net.ctc.model import CTCNet


class RunnerRnntMfs(RunnerCtcBaseline):
    """Transducer（CTC+RNN-T，MFS 融合）：训练与三流推理合在一个类里。"""

    STREAMS = ("ctc", "rnnt", "fusion")
    FORWARD_BATCH = 64
    JOINT_CHUNK = 256
    JOINT_BUDGET = 16000000  # 单次联合后验的元素上限(约 64 MB float32)

    def _apply_train_defaults(self):
        """补齐 Transducer 训练默认值：arch=small_rnnt_frozen、rnnt_weight=0.3、freeze_encoder=True（YAML 显式值优先）。"""
        config = self.train_cfg
        if not config.get("arch"):
            config["arch"] = "small_rnnt_frozen"
        if not config.get("rnnt_weight"):
            config["rnnt_weight"] = 0.3
        if "freeze_encoder" not in config:
            config["freeze_encoder"] = True

    def train(self):
        """按 train 段参数训练 Transducer：走父类主循环（CTC + RNN-T 联合损失，冻结主干只训联合网络）。"""
        super().train()

    def _apply_infer_args(self):
        """父类 infer 段参数之外，再取出本 Runner 独有的打分流列表。"""
        super()._apply_infer_args()
        self.streams = list(self.infer_cfg.get("streams") or list(self.STREAMS))

    def _apply_model(self, ckpt_path):
        """载入含 Transducer 分支的模型。"""
        vocab = load_vocab(VOCAB_PATH)
        state = torch.load(ckpt_path, map_location="cpu")
        arch = state.get("arch", "small")
        model = CTCNet(AUDIO["n_mels"], len(vocab), MODEL_VARIANTS[arch])
        model.load_state_dict(state["model"])
        if getattr(model, "rnnt", None) is None:
            raise SystemExit("ckpt 不含 Transducer 分支，请用 --arch small_rnnt 训练后再评估")
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        model.to(device).eval()
        print("[model] %s (arch=%s, dev_loss=%.4f)"
              % (ckpt_path.replace("\\", "/").split("/")[-1], arch,
                 state.get("best_loss", float("nan"))), flush=True)
        return model, vocab, device

    def _forward_pair(self, model, device, mels):
        """批量前向：逐条返回 (log_probs[T,V] numpy, hidden[T,H] 张量)。"""
        order = np.argsort([mel.shape[0] for mel in mels])
        logps = [None] * len(mels)
        hiddens = [None] * len(mels)
        for start in range(0, len(order), self.FORWARD_BATCH):
            indices = order[start : start + self.FORWARD_BATCH]
            chunk = [mels[index] for index in indices]
            max_len = max(mel.shape[0] for mel in chunk)
            padded = torch.zeros(len(chunk), max_len, chunk[0].shape[1])
            for row, mel in enumerate(chunk):
                padded[row, : mel.shape[0]] = torch.from_numpy(mel)
            with torch.no_grad(), torch.cuda.amp.autocast(enabled=device.type == "cuda"):
                logits, hidden = model(padded.to(device), with_hidden=True)
            probs = logits.float().log_softmax(dim=-1).cpu().numpy()
            out_lengths = model.logits_lengths(torch.tensor([mel.shape[0] for mel in chunk]))
            for row, index in enumerate(indices):
                frames = int(out_lengths[row])
                logps[index] = probs[row, :frames]
                hiddens[index] = hidden[row, :frames]  # 留在显存，逐条算联合后验
        return logps, hiddens

    def _apply_keywords(self, keyword_ids):
        """关键词单元序列 -> (targets[K,U] int32, lengths[K] int32)。"""
        targets = np.zeros((len(keyword_ids), max(len(ids) for ids in keyword_ids)),
                           dtype=np.int32)
        lengths = np.zeros(len(keyword_ids), dtype=np.int32)
        for row, ids in enumerate(keyword_ids):
            targets[row, : len(ids)] = ids
            lengths[row] = len(ids)
        return targets, lengths

    def _apply_rnnt(self, model, hidden, targets, lengths, vocab_size):
        """一条音频的逐关键词 Transducer 分数 [K, T]；按显存预算分组算联合后验。"""
        frames = hidden.shape[0]
        per_keyword = max(1, frames * targets.shape[1] * vocab_size)
        group = max(1, min(len(lengths), int(self.JOINT_BUDGET // per_keyword)))
        scores = []
        with torch.no_grad():
            for start in range(0, len(lengths), group):
                rows = slice(start, start + group)
                batch = torch.from_numpy(targets[rows]).to(hidden.device)
                joint = model.rnnt.keyword_logits(hidden, batch, chunk=self.JOINT_CHUNK)
                posteriors = joint.float().log_softmax(dim=-1).cpu().numpy()
                scores.append(score_keywords(posteriors, targets[rows], lengths[rows], blank=0))
                del joint, posteriors
        return np.concatenate(scores, axis=0)

    def _score_record(self, model, bank, logp, hidden, targets, lengths, vocab_size):
        """一条音频 -> 三条打分流的逐关键词最高分(融合必须在同一帧上先融合再取最大)。"""
        ctc = bank.score(logp)
        rnnt = self._apply_rnnt(model, hidden, targets, lengths, vocab_size)
        return {
            "ctc": ctc.max(axis=1),
            "rnnt": rnnt.max(axis=1),
            "fusion": (0.5 * (ctc + rnnt)).max(axis=1),
        }

    def _collect_negative(self, model, bank, device, cmvn, records, limit, seed, noise_bank,
                          targets, lengths, vocab_size):
        """负样本逐关键词峰值(值/帧号)与总时长，三条打分流各一份。"""
        rng = random.Random(seed)
        count = len(KEYWORDS)
        values = {name: [[] for _ in range(count)] for name in self.STREAMS}
        frames = {name: [[] for _ in range(count)] for name in self.STREAMS}
        offset = 0
        for block_index, block in enumerate(self._iter_negative_blocks(records, limit)):
            mels = []
            for record in block:
                mel = read_item_mel("eval_neg", record)
                mel = normalize(torch.from_numpy(self._simulate_mel(mel, rng, noise_bank)), cmvn).numpy()
                mels.append(mel)
            logps, hiddens = self._forward_pair(model, device, mels)
            ctc = bank.score(np.concatenate(logps, axis=0))
            rnnt = np.concatenate(
                [self._apply_rnnt(model, hidden, targets, lengths, vocab_size)
                 for hidden in hiddens], axis=1
            )
            streams = {"ctc": ctc, "rnnt": rnnt, "fusion": 0.5 * (ctc + rnnt)}
            for name in self.STREAMS:
                stream = streams[name]
                for index in range(count):
                    peaks = pick_peaks(stream[index], PEAK_THRESHOLD, MIN_GAP_FRAMES)
                    values[name][index].extend(stream[index][peaks].tolist())
                    frames[name][index].extend((peaks + offset).tolist())
            offset += int(sum(logp.shape[0] for logp in logps))
            if device.type == "cuda":
                torch.cuda.empty_cache()
            print("[neg] 块 %d: 累计 %.1f 小时, ctc 峰值 %d / rnnt 峰值 %d"
                  % (block_index, offset / 360000.0,
                     sum(len(v) for v in values["ctc"]), sum(len(v) for v in values["rnnt"])),
                  flush=True)
        return values, frames, offset / 360000.0

    def _collect_positive(self, model, bank, device, cmvn, limit, noise_bank, targets, lengths,
                          vocab_size):
        """正样本每条取逐关键词最高分，返回 {流名: 分数[N,K]} 与标签索引[N]。"""
        records = load_index("eval_pos", limit)
        rng = random.Random(2027)
        mels = []
        for record in records:
            mel = read_item_mel("eval_pos", record)
            mel = normalize(torch.from_numpy(self._simulate_mel(mel, rng, noise_bank)), cmvn).numpy()
            mels.append(mel)
        logps, hiddens = self._forward_pair(model, device, mels)
        scores = {name: np.zeros((len(records), len(KEYWORDS)), dtype=np.float32)
                  for name in self.STREAMS}
        for row in range(len(records)):
            record_scores = self._score_record(
                model, bank, logps[row], hiddens[row], targets, lengths, vocab_size
            )
            for name in self.STREAMS:
                scores[name][row] = record_scores[name]
        labels = np.array(
            [KEYWORDS.index(record["keyword"]) if record.get("keyword") in KEYWORDS else -1
             for record in records]
        )
        return scores, labels

    def infer(self):
        """按 infer 段的 streams 逐流跑收集 + 标定 + 报告，并写 *_infer.json。"""
        self._apply_infer_args()
        random.seed(self.seed)
        np.random.seed(self.seed)
        index_path = os.path.join(FEATURE_DIR, "eval_neg", "index.jsonl")
        if not os.path.exists(index_path):
            raise SystemExit("缺少负样本特征包，请先运行 build_features.py --split eval_neg")

        ckpt_path = self.ckpt
        if not os.path.isabs(ckpt_path):
            ckpt_path = os.path.join(PROJECT_ROOT, ckpt_path)
        model, vocab, device = self._apply_model(ckpt_path)
        cmvn = load_cmvn(CMVN_PATH)
        noise_bank = load_noise_bank()
        keyword_ids = [units_to_ids(keyword_to_units(word), vocab) for word in KEYWORDS]
        bank = KeywordBank(keyword_ids)
        targets, lengths = self._apply_keywords(keyword_ids)
        records = load_index("eval_neg", self.neg_limit)
        print("[eval] 关键词 %d 个, 负样本 %d 条, vocab=%d"
              % (len(KEYWORDS), len(records), len(vocab)))

        neg_values, neg_frames, hours = self._collect_negative(
            model, bank, device, cmvn, records, self.neg_limit, self.seed, noise_bank,
            targets, lengths, len(vocab),
        )
        pos_scores, pos_labels = self._collect_positive(
            model, bank, device, cmvn, self.pos_limit, noise_bank, targets, lengths, len(vocab)
        )
        print("[eval] 正样本 %d 条, 负样本时长 %.1f h" % (len(pos_labels), hours), flush=True)

        summary = {}
        for name in self.streams:
            print("\n########## 打分流: %s ##########" % name)
            report = self._apply_report(neg_values[name], neg_frames[name], hours,
                                        pos_scores[name], pos_labels, self.targets)
            summary[name] = {
                "targets": self.targets,
                "mean_recall": {key: value["mean_recall"] for key, value in report.items()},
                "words": {
                    keyword: {key: report[key]["words"][keyword] for key in report}
                    for keyword in KEYWORDS
                },
            }

        out = os.path.join(
            RUN_DIR, "%s_infer.json" % os.path.splitext(os.path.basename(ckpt_path))[0]
        )
        with open(out, "w", encoding="utf-8") as handle:
            json.dump({"ckpt": self.ckpt, "hours": round(hours, 3), "streams": summary},
                      handle, ensure_ascii=False, indent=2)
        print("[out] %s" % out, flush=True)


RUNNER = RunnerRnntMfs  # 供 KWS/train.py 统一入口按 --engine 分发


def main():
    if len(sys.argv) < 2 or sys.argv[1] not in ("train", "infer"):
        print("用法: python -m KWS.task.alarm_kws.engine.runner_rnnt_mfs {train|infer}")
        raise SystemExit(2)
    runner = RunnerRnntMfs(load_config("kws_rnnt_mfs"))
    if sys.argv[1] == "train":
        runner.train()
    else:
        runner.infer()


# --- 为兼容其它模块保留的模块级别名（沿用原 runner_eval_mfs.py 的顶层函数名）---
_apply_model = RunnerRnntMfs._apply_model
_forward_pair = RunnerRnntMfs._forward_pair
_apply_keywords = RunnerRnntMfs._apply_keywords
_apply_rnnt = RunnerRnntMfs._apply_rnnt
_score_record = RunnerRnntMfs._score_record
_collect_negative = RunnerRnntMfs._collect_negative
_collect_positive = RunnerRnntMfs._collect_positive
_iter_negative_blocks = RunnerCtcBaseline._iter_negative_blocks
_simulate_mel = RunnerCtcBaseline._simulate_mel
_apply_report = RunnerCtcBaseline._apply_report


if __name__ == "__main__":
    main()
