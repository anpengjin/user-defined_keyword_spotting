"""CTC 帧同步关键词搜索（移植自 CTC/ctc_streaming_search.py）。

状态布局为 2U+1：`[blank, u1, blank, u2, ..., blank]`；状态 0/1 每帧重启，
允许关键词从任意帧开始，末尾取 U_phi-1 与 U_phi-2 两行的较大者作为该帧激活。

与原实现的差异：
  1. 逐帧标量改为 Python float 列表，避免大量 torch 小算子；
  2. `postprocessing` 改为返回 float（见 base.py 说明）。
算法本身（含 PSD 跳帧）与原实现一致。
"""
import math

import torch

from KWS.task.alarm_kws.search.kwstream.base import KWSBaseSearch, PH


class CTCPsdStreamingSearch(KWSBaseSearch):
    """带 PSD（blank 后验剪枝）的 CTC 前缀搜索，阈值为 1.0 时等价于不剪枝。"""

    def __init__(self, blank=0, max_keep_blank_threshold=1.0):
        super().__init__(blank)
        if not max_keep_blank_threshold or not 0 < max_keep_blank_threshold <= 1.0:
            raise ValueError("max_keep_blank_threshold 需落在 (0, 1] 内")
        self.prune_threshold = max_keep_blank_threshold

    def forward(self, logits, targets, logits_lens, target_lens):
        """logits: [1, T, V] 的模型输出 -> 逐帧激活分数列表。"""
        posteriors = torch.log_softmax(logits, dim=-1)
        log_prob, alpha, start, total = self.streaming_search(
            posteriors, targets, logits_lens, target_lens
        )
        return log_prob, self.postprocessing(alpha, total), start, total

    def streaming_search(self, posteriors, targets, logits_lens, target_lens):
        """逐帧 Viterbi(max) 递推，返回 (末帧对数分, 分数/起点/步数三个列表)。"""
        if posteriors.shape[0] != 1:
            raise ValueError("原实现只支持 B=1，实际 %d" % posteriors.shape[0])
        frames = posteriors.shape[1]
        units = int(target_lens[0].item())
        keyword = [int(token) for token in targets[0, :units].tolist()]
        logp = posteriors[0].tolist()
        states = 2 * units + 1
        alpha = [[-1e35] * states for _ in range(frames)]
        start = [[0] * states for _ in range(frames)]
        total = [[0] * states for _ in range(frames)]
        alpha_each_t, start_each_t, total_each_t = [PH] * frames, [PH] * frames, [PH] * frames
        prev = None  # 上一个真正参与递推的帧号（PSD 跳过的帧不递推）
        for t in range(frames):
            if math.exp(logp[t][self.blank]) > self.prune_threshold:
                continue
            first = prev is None
            for u in range(states):
                if u <= 1:
                    alpha[t][u] = 0.0
                    start[t][u] = 0 if first else t
                    total[t][u] = 1
                    continue
                if first:
                    alpha[t][u] = -1e35
                    start[t][u] = -1
                    total[t][u] = 0
                    continue
                self._apply_state(alpha, start, total, prev, t, u, keyword, logp)
            index = states - 1 if alpha[t][states - 1] >= alpha[t][states - 2] else states - 2
            alpha_each_t[t] = alpha[t][index]
            start_each_t[t] = start[t][index]
            total_each_t[t] = total[t][index]
            prev = t
        log_prob = alpha_each_t[-1] if alpha_each_t and alpha_each_t[-1] != PH else PH
        return log_prob, alpha_each_t, start_each_t, total_each_t

    def _apply_state(self, alpha, start, total, prev, t, u, keyword, logp):
        """单状态转移：blank 状态只能从 blank 过来，词表状态有三条来路。"""
        if u % 2 == 0:
            from_blank = alpha[prev][u] + logp[prev][self.blank]
            from_vocab = alpha[prev][u - 1] + logp[prev][self.blank]
            if from_blank >= from_vocab:
                alpha[t][u] = from_blank
                start[t][u] = start[prev][u]
                total[t][u] = total[prev][u] + 1
            else:
                alpha[t][u] = from_vocab
                start[t][u] = start[prev][u - 1]
                total[t][u] = total[prev][u - 1] + 1
            return
        token = logp[prev][keyword[u // 2]]
        candidates = (
            (alpha[prev][u - 2], start[prev][u - 2], total[prev][u - 2]),
            (alpha[prev][u - 1], start[prev][u - 1], total[prev][u - 1]),
            (alpha[prev][u], start[prev][u], total[prev][u]),
        )
        best = max(candidates, key=lambda item: item[0])
        alpha[t][u] = best[0] + token
        start[t][u] = best[1]
        total[t][u] = best[2] + 1


class CTCFsdStreamingSearch(KWSBaseSearch):
    """CTC 帧同步搜索入口（PSD 阈值 1.0，即不剪枝），对应原仓库主推的 CTC-FSD。

    注意：原仓库在本类里对 CTCPsd 的输出 `postprocessing` 了第二次（分数被重复归一化，
    只有 1 帧可达时会被放大到 exp(3.5)≈33），本移植只保留一次，与本项目 numba 版一致。
    """

    def __init__(self, blank=0):
        super().__init__(blank)
        self.ctc_psd_decode = CTCPsdStreamingSearch(blank=blank, max_keep_blank_threshold=1.0)

    def forward(self, logits, targets, logits_lens, target_lens):
        """logits: [1, T, V]；targets: [1, U] -> (末帧对数分, 逐帧激活, 起点, 步数)。"""
        return self.ctc_psd_decode(logits, targets, logits_lens, target_lens)
