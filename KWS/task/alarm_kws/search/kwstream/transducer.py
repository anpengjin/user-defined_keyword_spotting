"""Transducer 分支的关键词搜索（移植自 Transducer/trans_streaming_search.py）。

约定与原实现一致：联合后验形状 `[1, T, U+1, V]`，预测网络输入
`[blank, u1, ..., uU]`，状态 u 表示"已发出 u 个单元"。状态 0 每帧重启。

TDT 版本额外需要 `t2skip`（由 TDT 贪心搜索给出，原仓库未提供该部分代码），
这里保留接口以便后续接入；本项目当前只训练 RNN-T 版本（见 RunnerCtcBaseline 的 rnnt_weight）。
"""
import torch

from KWS.task.alarm_kws.search.kwstream.base import KWSBaseSearch, PH


class RNNTStreamingSearch(KWSBaseSearch):
    """RNN-T 关键词搜索（TDT-KWS 论文的 Transducer 分支）。"""

    def __init__(self, blank=0):
        super().__init__(blank)

    def forward(self, logits, targets, logits_lens, target_lens):
        """logits: [1, T, U+1, V] 的联合网络输出 -> 逐帧激活分数列表。"""
        posteriors = torch.log_softmax(logits, dim=-1)
        log_prob, alpha, start, total = self.streaming_search(
            posteriors, targets, logits_lens, target_lens
        )
        return log_prob, self.postprocessing(alpha, total), start, total

    def streaming_search(self, posteriors, targets, logits_lens, target_lens):
        """逐帧 Viterbi(max) 递推，返回 (末帧对数分, 分数/起点/步数三个列表)。"""
        if posteriors.shape[0] != 1:
            raise ValueError("原实现只支持 B=1，实际 %d" % posteriors.shape[0])
        frames, states = posteriors.shape[1], posteriors.shape[2]
        last = int(target_lens[0].item())
        if last + 1 > states:
            raise ValueError("联合后验的状态维需为 U+1，实际 %d" % states)
        keyword = [int(token) for token in targets[0, :last].tolist()]
        alpha = [[-1000.0] * states for _ in range(frames)]
        start = [[0] * states for _ in range(frames)]
        total = [[0] * states for _ in range(frames)]
        alpha_each_t, start_each_t, total_each_t = [PH] * frames, [PH] * frames, [PH] * frames
        logp = posteriors[0]
        for t in range(frames):
            for u in range(states):
                if u == 0:
                    alpha[t][u] = 0.0
                    start[t][u] = 0 if t == 0 else t
                    total[t][u] = 1
                elif t == 0:
                    alpha[t][u] = alpha[t][u - 1] + self._value(logp, 0, u - 1, keyword[u - 1])
                    start[t][u] = 0
                    total[t][u] = u + 1
                else:
                    from_left = alpha[t - 1][u] + self._value(logp, t - 1, u, self.blank)
                    from_down = alpha[t][u - 1] + self._value(logp, t, u - 1, keyword[u - 1])
                    if from_left >= from_down:
                        alpha[t][u] = from_left
                        start[t][u] = start[t - 1][u]
                        total[t][u] = total[t - 1][u] + 1
                    else:
                        alpha[t][u] = from_down
                        start[t][u] = start[t][u - 1]
                        total[t][u] = total[t][u - 1] + 1
            alpha_each_t[t] = alpha[t][last] + self._value(logp, t, last, self.blank)
            start_each_t[t] = start[t][last]
            total_each_t[t] = total[t][last] + 1  # 收尾的 blank 转移
        log_prob = float(alpha_each_t[-1]) if alpha_each_t else PH
        return log_prob, alpha_each_t, start_each_t, total_each_t

    @staticmethod
    def _value(logp, t, u, token):
        """取 (t, u) 状态上指定 token 的对数后验。"""
        return float(logp[t, u, token])


class TDTStreamingSearch(KWSBaseSearch):
    """Token-and-Duration Transducer 搜索，需外部提供逐帧跳帧数 t2skip。"""

    def __init__(self, durations, blank=0):
        super().__init__(blank)
        self.durations = list(durations)
        self.n_durations = len(self.durations)

    def forward(self, logits, targets, logits_lens, target_lens, t2skip=None):
        """logits: [1, T, U+1, V + n_durations]，末尾 n_durations 维为时长后验。"""
        if t2skip is None:
            raise ValueError('需要提供逐帧跳帧数 t2skip（由 TDT 贪心搜索给出）')
        target_posteriors = torch.log_softmax(logits[:, :, :, : -self.n_durations], dim=-1)
        log_prob, alpha, start, total = self.streaming_search(
            target_posteriors, targets, logits_lens, target_lens, t2skip
        )
        return log_prob, self.postprocessing(alpha, total), start, total

    def streaming_search(self, posteriors, targets, logits_lens, target_lens, t2skip=None):
        """按 t2skip 跳帧递推；未跳过的帧做一次普通 RNN-T 转移。"""
        if t2skip is None:
            raise ValueError('需要提供逐帧跳帧数 t2skip')
        if posteriors.shape[0] != 1:
            raise ValueError("原实现只支持 B=1，实际 %d" % posteriors.shape[0])
        frames, states = posteriors.shape[1], posteriors.shape[2]
        last = int(target_lens[0].item())
        keyword = [int(token) for token in targets[0, :last].tolist()]
        alpha = [[-1000.0] * states for _ in range(frames)]
        start = [[0] * states for _ in range(frames)]
        total = [[0] * states for _ in range(frames)]
        alpha_each_t, start_each_t, total_each_t = [PH] * frames, [PH] * frames, [PH] * frames
        logp = posteriors[0]
        t = 0
        while t < frames:
            for u in range(states):
                if u == 0:
                    alpha[t][u] = 0.0
                    start[t][u] = 0 if t == 0 else t
                    total[t][u] = 1
                elif t == 0:
                    alpha[t][u] = alpha[t][u - 1] + float(logp[0, u - 1, keyword[u - 1]])
                    start[t][u] = 0
                    total[t][u] = u + 1
                else:
                    from_left = alpha[t - 1][u] + float(logp[t - 1, u, self.blank])
                    from_down = alpha[t][u - 1] + float(logp[t, u - 1, keyword[u - 1]])
                    if from_left >= from_down:
                        alpha[t][u] = from_left
                        start[t][u] = start[t - 1][u]
                        total[t][u] = total[t - 1][u] + 1
                    else:
                        alpha[t][u] = from_down
                        start[t][u] = start[t][u - 1]
                        total[t][u] = total[t][u - 1] + 1
            alpha_each_t[t] = alpha[t][last] + float(logp[t, last, self.blank])
            start_each_t[t] = start[t][last]
            total_each_t[t] = total[t][last] + 1
            t += int(t2skip[t])
        log_prob = float(alpha_each_t[-1]) if alpha_each_t else PH
        return log_prob, alpha_each_t, start_each_t, total_each_t
