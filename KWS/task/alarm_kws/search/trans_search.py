"""RNNTStreamingSearch(Transducer 分支)的可批量复现。

来源: https://github.com/x-lance/kwstreamingsearch
      KWStreamingSearch/Transducer/trans_streaming_search.py (Apache-2.0)
论文: TDT-KWS (arXiv:2403.13332) / MFA-KWS (arXiv:2412.12635)

与原始实现的差异(仅为评估提速与接入本项目):
  1. 原实现逐关键词、逐帧用 Python + torch 索引；这里编译为 numba，
     并一次处理 K 个关键词(联合后验 [K, T, U+1, V] 由 RNNTHead.keyword_logits 产出)。
  2. 状态 u=0 每帧重启(与 CTC 分支的逐帧重启一致)，即关键词可从任意帧开始。
  3. 打分公式保持原样: exp((log_alpha + bonus) / total_steps)，路径步数 > timeout 置 0。
"""
import numpy as np

try:
    from numba import njit

    HAS_NUMBA = True
except Exception:  # pragma: no cover
    HAS_NUMBA = False

BONUS = 3.5
TIMEOUT = 100


if HAS_NUMBA:

    @njit(cache=True)
    def _rnnt_batch(posteriors, targets, target_lens, blank, bonus, timeout):
        """Viterbi(max) 递推，返回 [K, T] 激活分数。

        posteriors: [K, T, U_max+1, V] 的对数后验(联合网络输出 + log_softmax)
        targets:    [K, U_max] 关键词单元 id
        target_lens:[K] 每个关键词的有效单元数 U
        """
        n_kw = posteriors.shape[0]
        frames = posteriors.shape[1]
        states = posteriors.shape[2]
        out = np.zeros((n_kw, frames), dtype=np.float32)
        for k in range(n_kw):
            last = target_lens[k]
            cur = np.full(states, -1e35, dtype=np.float32)
            nxt = np.full(states, -1e35, dtype=np.float32)
            cur_start = np.zeros(states, dtype=np.int32)
            nxt_start = np.zeros(states, dtype=np.int32)
            cur_total = np.zeros(states, dtype=np.int32)
            nxt_total = np.zeros(states, dtype=np.int32)
            for t in range(frames):
                for u in range(last + 1):
                    if u == 0:
                        # 任意帧重启: 状态 0 归零，路径从当前帧开始
                        nxt[u] = 0.0
                        nxt_start[u] = t
                        nxt_total[u] = 1
                    elif t == 0:
                        # 首帧只能沿状态维向下(连续发射标签)
                        nxt[u] = nxt[u - 1] + posteriors[k, 0, u - 1, targets[k, u - 1]]
                        nxt_start[u] = 0
                        nxt_total[u] = u + 1
                    else:
                        from_left = cur[u] + posteriors[k, t - 1, u, blank]
                        from_down = nxt[u - 1] + posteriors[k, t, u - 1, targets[k, u - 1]]
                        if from_left >= from_down:
                            nxt[u] = from_left
                            nxt_start[u] = cur_start[u]
                            nxt_total[u] = cur_total[u] + 1
                        else:
                            nxt[u] = from_down
                            nxt_start[u] = nxt_start[u - 1]
                            nxt_total[u] = nxt_total[u - 1] + 1
                steps = nxt_total[last] + 1  # 收尾的那次 blank 转移
                if steps > timeout:
                    out[k, t] = 0.0
                else:
                    score = nxt[last] + posteriors[k, t, last, blank]
                    out[k, t] = np.exp((score + bonus) / steps)
                tmp = cur
                cur = nxt
                nxt = tmp
                tmp = cur_start
                cur_start = nxt_start
                nxt_start = tmp
                tmp = cur_total
                cur_total = nxt_total
                nxt_total = tmp
        return out


def score_keywords(posteriors, targets, target_lens, blank=0, bonus=BONUS, timeout=TIMEOUT):
    """posteriors [K, T, U+1, V] 对数后验 -> 逐关键词逐帧分数 [K, T]。"""
    posteriors = np.ascontiguousarray(posteriors, dtype=np.float32)
    return _rnnt_batch(
        posteriors, np.ascontiguousarray(targets, dtype=np.int32),
        np.ascontiguousarray(target_lens, dtype=np.int32), int(blank), float(bonus), int(timeout),
    )
