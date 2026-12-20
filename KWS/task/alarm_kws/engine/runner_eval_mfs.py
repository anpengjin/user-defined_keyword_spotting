"""MFS(CTC+RNN-T 融合)评估：与 CTC 基线做召回 / 误唤醒对比。

论文: TDT-KWS (arXiv:2403.13332) / MFA-KWS (arXiv:2412.12635)
解码取自 https://github.com/x-lance/kwstreamingsearch 的 MFSStreamingSearch:
  ctc    - CTC 帧同步关键词搜索(与基线 runner_eval_far.py 完全一致)
  rnnt   - Transducer 分支 RNNTStreamingSearch 的 numba 复现
  fusion - equ-dom 融合((ctc + rnnt) / 2)

正/负样本与 runner_eval_far.py 相同(mel 域远场仿真)，阈值按整机 FA24 预算逐词标定，
因此三者的召回率可直接与基线比较。

参数全部来自 config/eval_mfs.yaml（load_config 读取），打分/标定逻辑与原 eval_rnnt.py 一致。
"""
import random

import numpy as np
import torch

from KWS.task.alarm_kws.config import (
    AUDIO,
    CMVN_PATH,
    KEYWORDS,
    MODEL_VARIANTS,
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
from KWS.task.alarm_kws.engine.runner_eval_far import (
    MIN_GAP_FRAMES,
    PEAK_THRESHOLD,
    _apply_report,
    _iter_negative_blocks,
    _simulate_mel,
)
from KWS.task.alarm_kws.label import keyword_to_units, load_vocab, units_to_ids
from KWS.task.alarm_kws.search.decode_keyword import KeywordBank, pick_peaks
from KWS.task.alarm_kws.search.trans_search import score_keywords
from KWS.net.ctc.model import CTCNet


class RunnerEvalMfs:
    """CTC / RNN-T / 融合三流打分，按整机 FA24 预算标定后对比召回与误唤醒。"""

    STREAMS = ("ctc", "rnnt", "fusion")
    FORWARD_BATCH = 64
    JOINT_CHUNK = 256
    JOINT_BUDGET = 16000000  # 单次联合后验的元素上限(约 64 MB float32)

    def __init__(self, config):
        self.config = config
        # 把 YAML 键取成属性，默认值与原 argparse 一致
        self.ckpt = config.get("ckpt", "run/ctc_small_rnnt.pt")
        self.neg_limit = int(config.get("neg_limit", 0))
        self.pos_limit = int(config.get("pos_limit", 0))
        self.targets = [float(value) for value in config.get("targets", [1, 5, 10])]
        self.streams = list(config.get("streams", ["ctc", "rnnt", "fusion"]))
        self.seed = int(config.get("seed", 2026))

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
        for block_index, block in enumerate(_iter_negative_blocks(records, limit)):
            mels = []
            for record in block:
                mel = read_item_mel("eval_neg", record)
                mel = normalize(torch.from_numpy(_simulate_mel(mel, rng, noise_bank)), cmvn).numpy()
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
            mel = normalize(torch.from_numpy(_simulate_mel(mel, rng, noise_bank)), cmvn).numpy()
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

    def run(self):
        """跑完整评估：负样本峰值收集 -> 正样本打分 -> 逐流打印召回/误唤醒表。"""
        random.seed(self.seed)
        np.random.seed(self.seed)
        model, vocab, device = self._apply_model(self.ckpt)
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
        print("[eval] 正样本 %d 条, 负样本时长 %.1f h" % (len(pos_labels), hours))
        for name in self.streams:
            print("\n########## 打分流: %s ##########" % name)
            _apply_report(neg_values[name], neg_frames[name], hours, pos_scores[name],
                          pos_labels, self.targets)


def main():
    RunnerEvalMfs(load_config("eval_mfs")).run()


if __name__ == "__main__":
    main()
