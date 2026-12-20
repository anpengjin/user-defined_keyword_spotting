"""评估：18 个报警盒关键词的召回率与整机 24 小时误唤醒次数(FA/24h)。

参数全部来自 config/eval_far.yaml（load_config 读取），解码/标定逻辑与原 eval_far.py 一致。
正样本 = 留出音色 TTS 合成的 18 词 × 4 种上下文 × 多韵律
负样本 = 约 500 小时真实语音(Primewords / KeSpeech / AISHELL 留出集)
两者都在离线特征包里，先在 mel 域做远场仿真(加噪 + 时间平滑 + 增益)，
再走声学模型 -> 多关键词并行 Viterbi 关键词-填充打分。

工作点标定: 给 18 个关键词各分配 FA 预算(整机 FA24/18)，取负样本峰值的
相应分位数作为阈值，再统计逐词召回与整机(任一关键词触发)误唤醒。
"""
import os
import random

import numpy as np
import torch

from KWS.task.alarm_kws.config import (
    AUDIO,
    CKPT_PATH,
    CMVN_PATH,
    FEATURE_DIR,
    KEYWORDS,
    MODEL_VARIANTS,
    PROJECT_ROOT,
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
from KWS.task.alarm_kws.search.decode_keyword import KeywordBank, pick_peaks
from KWS.net.ctc.model import CTCNet
from KWS.task.alarm_kws.label import keyword_to_units, load_vocab, units_to_ids

BLOCK_FRAMES = 60000  # 约 10 分钟一个块，控制内存与 Viterbi 长度
MIN_GAP_FRAMES = 50   # 同一关键词 0.5 秒内只算一次触发
PEAK_THRESHOLD = -1.0 # 峰值收集下界(置信度约在 -0.5~0)，远低于工作点


class RunnerEvalFar:
    """标定逐词阈值并给出召回率与整机 FA/24h。"""

    def __init__(self, config):
        self.config = config
        # 键名与原 argparse 的 dest 一一对应，默认值沿用原代码
        self.neg_limit = int(config.get("neg_limit", 0))
        self.pos_limit = int(config.get("pos_limit", 0))
        self.targets = [float(value) for value in config.get("targets", [1, 2, 5, 10, 20])]
        self.stage2 = bool(config.get("stage2", False))
        self.ckpt = config.get("ckpt", CKPT_PATH)
        self.seed = int(config.get("seed", 2026))

    @staticmethod
    def _apply_stage2(stage2, device, mel, peaks, keyword_index):
        """二阶段校验：只保留分类器判为该关键词的候选点。"""
        if stage2 is None or peaks.size == 0:
            return peaks
        from KWS.task.alarm_kws.search.stage2 import _apply_window, score_windows

        windows = [_apply_window(mel, int(frame), rng=None) for frame in peaks]
        probs = score_windows(stage2, device, windows)
        accepted = (probs.argmax(axis=1) == keyword_index)
        return peaks[accepted]

    @staticmethod
    def _apply_stage2_scores(stage2, device, mel, confidence, best):
        """正样本：逐关键词取最高置信度那一帧，若二阶段判为其他类则判负。"""
        from KWS.task.alarm_kws.search.stage2 import _apply_window, score_windows

        peaks = confidence.argmax(axis=1)
        windows = [_apply_window(mel, int(frame), rng=None) for frame in peaks]
        probs = score_windows(stage2, device, windows)
        keep = probs.argmax(axis=1) == np.arange(len(KEYWORDS))
        return np.where(keep, best, -1e9).astype(np.float32)

    @staticmethod
    def _apply_model(ckpt_path):
        """载入声学模型；结构由 ckpt 中的 arch 字段决定。"""
        vocab = load_vocab(VOCAB_PATH)
        state = torch.load(ckpt_path, map_location="cpu")
        arch = state.get("arch", "small")
        model = CTCNet(AUDIO["n_mels"], len(vocab), MODEL_VARIANTS[arch])
        model.load_state_dict(state["model"])
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        model.to(device).eval()
        print("[model] %s (arch=%s, dev_loss=%.4f)"
              % (os.path.basename(ckpt_path), arch, state.get("best_loss", float("nan"))), flush=True)
        return model, vocab, device

    @staticmethod
    def _simulate_mel(mel, rng, noise_bank):
        """mel 域远场仿真：加噪 + 时间平滑(混响近似) + 随机增益。"""
        if noise_bank is not None and rng.random() < 0.7:
            start = rng.randint(0, max(0, noise_bank.shape[0] - mel.shape[0]))
            noise = noise_bank[start : start + mel.shape[0]]
            if noise.shape[0] == mel.shape[0]:
                gain = float(mel.mean() - rng.uniform(5.0, 15.0) - noise.mean())
                mel = np.logaddexp(mel, noise + gain)
        if rng.random() < 0.5:
            mel = 0.65 * mel + 0.35 * RunnerEvalFar._smooth(mel, 3)
        mel = mel + rng.uniform(-6.0, 6.0)
        return mel

    @staticmethod
    def _smooth(mel, kernel):
        """时间维平均，近似混响拖尾。"""
        tensor = torch.from_numpy(mel).t().unsqueeze(0)
        pooled = torch.nn.functional.avg_pool1d(tensor, kernel_size=kernel, stride=1, padding=kernel // 2)
        return (0.6 * tensor + 0.4 * pooled).squeeze(0).t().numpy()

    @staticmethod
    def _forward(model, device, mels):
        """批量前向，返回与输入同序的 log_probs 列表。"""
        lengths = [mel.shape[0] for mel in mels]
        order = np.argsort(lengths)
        results = [None] * len(mels)
        batch_size = 64
        for start in range(0, len(order), batch_size):
            indices = order[start : start + batch_size]
            chunk = [mels[index] for index in indices]
            max_len = max(mel.shape[0] for mel in chunk)
            padded = torch.zeros(len(chunk), max_len, chunk[0].shape[1])
            for row, mel in enumerate(chunk):
                padded[row, : mel.shape[0]] = torch.from_numpy(mel)
            with torch.no_grad(), torch.cuda.amp.autocast(enabled=device.type == "cuda"):
                logits = model(padded.to(device))
                log_probs = logits.float().log_softmax(dim=-1).cpu().numpy()
            out_lengths = model.logits_lengths(torch.tensor([mel.shape[0] for mel in chunk]))
            for row, index in enumerate(indices):
                results[index] = log_probs[row, : int(out_lengths[row])]
        return results

    @staticmethod
    def _iter_negative_blocks(records, limit):
        """把负样本按帧数切成块。"""
        block, frames = [], 0
        for record in records[:limit] if limit else records:
            block.append(record)
            frames += record["frames"]
            if frames >= BLOCK_FRAMES:
                yield block
                block, frames = [], 0
        if block:
            yield block

    @staticmethod
    def _collect_negative_peaks(model, bank, device, cmvn, records, limit, seed, noise_bank, stage2=None):
        """负样本流上的逐关键词峰值(值/帧号)与总时长。"""
        rng = random.Random(seed)
        keyword_count = len(KEYWORDS)
        values = [[] for _ in range(keyword_count)]
        frames = [[] for _ in range(keyword_count)]
        offset, peak_total = 0, 0
        for block_index, block in enumerate(RunnerEvalFar._iter_negative_blocks(records, limit)):
            mels = []
            for record in block:
                mel = read_item_mel("eval_neg", record)
                mel = normalize(torch.from_numpy(
                    RunnerEvalFar._simulate_mel(mel, rng, noise_bank)), cmvn).numpy()
                mels.append(mel)
            probs = RunnerEvalFar._forward(model, device, mels)
            block_frames = sum(log_probs.shape[0] for log_probs in probs)
            confidence = bank.score(np.concatenate(probs, axis=0))
            block_mel = np.concatenate(mels, axis=0)
            for keyword_index in range(keyword_count):
                peaks = pick_peaks(confidence[keyword_index], PEAK_THRESHOLD, MIN_GAP_FRAMES)
                peaks = RunnerEvalFar._apply_stage2(stage2, device, block_mel, peaks, keyword_index)
                peak_total += int(peaks.size)
                values[keyword_index].extend(confidence[keyword_index][peaks].tolist())
                frames[keyword_index].extend((peaks + offset).tolist())
            offset += block_frames
            if device.type == "cuda":
                torch.cuda.empty_cache()  # Windows 不支持 expandable_segments，需手动回收
            if block_index % 5 == 0:
                print("[neg] 块 %d: 累计 %.1f 小时, 候选点 %d 个"
                      % (block_index, offset / 360000.0, peak_total), flush=True)
        return values, frames, offset / 360000.0

    @staticmethod
    def _collect_positive_scores(model, bank, device, cmvn, limit, noise_bank, stage2=None):
        """正样本每条取逐关键词最高置信度，返回 (分数矩阵[N,K], 标签索引[N])。"""
        records = load_index("eval_pos", limit)
        rng = random.Random(2027)
        mels = []
        for record in records:
            mel = read_item_mel("eval_pos", record)
            mel = normalize(torch.from_numpy(
                RunnerEvalFar._simulate_mel(mel, rng, noise_bank)), cmvn).numpy()
            mels.append(mel)
        probs = RunnerEvalFar._forward(model, device, mels)
        scores = np.zeros((len(records), len(KEYWORDS)), dtype=np.float32)
        for index, log_probs in enumerate(probs):
            confidence = bank.score(log_probs)
            best = confidence.max(axis=1)
            if stage2 is not None:
                best = RunnerEvalFar._apply_stage2_scores(stage2, device, mels[index], confidence, best)
            scores[index] = best
        labels = np.array(
            [KEYWORDS.index(record["keyword"]) if record.get("keyword") in KEYWORDS else -1
             for record in records]
        )
        return scores, labels

    @staticmethod
    def _threshold_for_budget(neg_values, budget):
        """取使触发数 <= budget 的阈值。"""
        if not neg_values:
            return 0.0
        ordered = np.sort(np.asarray(neg_values, dtype=np.float32))
        allowed = int(max(0, budget))
        if allowed >= ordered.size:
            return float(ordered.min()) - 0.01
        return float(ordered[-(allowed + 1)]) + 1e-6

    @staticmethod
    def _apply_report(neg_values, neg_frames, hours, pos_scores, pos_labels, targets):
        """按整机 FA24 预算标定逐词阈值并输出召回/误唤醒表。"""
        for target in targets:
            budget = target / len(KEYWORDS) * hours / 24.0
            thresholds = [
                RunnerEvalFar._threshold_for_budget(neg_values[index], budget)
                for index in range(len(KEYWORDS))
            ]
            print("\n=== 整机 FA24<=%.0f (每词预算 %.2f 次/%.1f h) ===" % (target, budget, hours))
            print("关键词\t阈值\t召回率\t本词FA24\t跨词误触发率")
            recalls = []
            for index, keyword in enumerate(KEYWORDS):
                positives = pos_scores[pos_labels == index, index]
                recall = float((positives >= thresholds[index]).mean()) if positives.size else float("nan")
                recalls.append(recall)
                others = pos_labels != index
                cross = pos_scores[others, index]
                cross_rate = float((cross >= thresholds[index]).mean()) if cross.size else float("nan")
                false_alarms = float(
                    (np.asarray(neg_values[index], dtype=np.float32) >= thresholds[index]).sum()
                )
                print("%s\t%.2f\t%.3f\t%.1f\t%.3f"
                      % (keyword, thresholds[index], recall, false_alarms * 24.0 / max(hours, 1e-6),
                         cross_rate))
            combined = RunnerEvalFar._combined_events(neg_values, neg_frames, thresholds)
            mean_recall = float(np.nanmean(recalls))
            print("平均召回率 %.3f | 整机实际误唤醒 %.1f 次/24h (%.1f h 中出现 %d 次)"
                  % (mean_recall, combined * 24.0 / max(hours, 1e-6), hours, combined))

    @staticmethod
    def _combined_events(neg_values, neg_frames, thresholds):
        """整机误唤醒：把各关键词超阈峰值按 1 秒桶去重合并计数。"""
        buckets = set()
        for index, threshold in enumerate(thresholds):
            values = np.asarray(neg_values[index], dtype=np.float32)
            if values.size == 0:
                continue
            frames = np.asarray(neg_frames[index], dtype=np.int64)
            hit = values >= threshold
            buckets.update((frames[hit] // 100).tolist())
        return len(buckets)

    def run(self):
        """载入模型与特征包，跑负样本峰值收集、正样本打分与阈值标定。"""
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
        records = load_index("eval_neg", self.neg_limit)
        print("[eval] 关键词 %d 个, 负样本 %d 条" % (len(KEYWORDS), len(records)))
        stage2 = None
        if self.stage2:
            from KWS.task.alarm_kws.search.stage2 import load_stage2

            stage2 = load_stage2(device=device)
            print("[eval] 二阶段校验: %s" % ("启用" if stage2 is not None else "未找到模型，跳过"))

        neg_values, neg_frames, hours = self._collect_negative_peaks(
            model, bank, device, cmvn, records, self.neg_limit, self.seed, noise_bank, stage2
        )
        pos_scores, pos_labels = self._collect_positive_scores(
            model, bank, device, cmvn, self.pos_limit, noise_bank, stage2
        )
        print("[eval] 正样本 %d 条, 负样本时长 %.1f h" % (len(pos_scores), hours))
        self._apply_report(neg_values, neg_frames, hours, pos_scores, pos_labels, self.targets)


def main():
    RunnerEvalFar(load_config("eval_far")).run()


# --- 为兼容旧调用保留的模块级别名（eval_rnnt / eval_cdc 等仍按原名字 import）---
_apply_model = RunnerEvalFar._apply_model
_simulate_mel = RunnerEvalFar._simulate_mel
_forward = RunnerEvalFar._forward
_iter_negative_blocks = RunnerEvalFar._iter_negative_blocks
_threshold_for_budget = RunnerEvalFar._threshold_for_budget
_apply_report = RunnerEvalFar._apply_report


if __name__ == "__main__":
    main()
