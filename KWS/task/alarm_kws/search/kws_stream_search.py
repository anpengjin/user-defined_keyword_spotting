"""KWStreamingSearch 的 CTC 帧同步搜索(CTCFsdStreamingSearch)的可批量复现。

来源: https://github.com/x-lance/kwstreamingsearch
      KWStreamingSearch/CTC/ctc_streaming_search.py (Apache-2.0)

与原始实现的差异(仅为评估提速与接入本项目):
  1. 原实现逐关键词、逐帧用 Python 循环；这里用 numba 批量编译，语义保持一致。
  2. 原实现的 PSD(prune_threshold=1.0) 在 exp(p_blank) > 1.0 时永不触发，故省略跳帧逻辑。
  3. 打分公式保持原样: exp((log_alpha + bonus) / total_steps)，bonus 默认 3.5。
"""
import numpy as np

try:
    from numba import njit

    HAS_NUMBA = True
except Exception:  # pragma: no cover
    HAS_NUMBA = False

from KWS.task.alarm_kws.search.decode_keyword import build_keyword_tokens, _skip_mask  # noqa: F401  (保持 token 构建一致)

BONUS = 3.5


if HAS_NUMBA:

    @njit(cache=True)
    def _fsd_batch(log_probs, token_table, token_mask, final_states, bonus):
        """逐帧重启的 Viterbi(max) 搜索，返回 [K, T] 激活分数。"""
        n_kw, states = token_table.shape
        frames = log_probs.shape[0]
        out = np.full((n_kw, frames), -1e9, dtype=np.float32)
        blank_lp = log_probs[:, 0].copy()
        for k in range(n_kw):
            cur = np.full(states, -1e35, dtype=np.float32)
            nxt = np.full(states, -1e35, dtype=np.float32)
            cur_total = np.zeros(states, dtype=np.int32)
            nxt_total = np.zeros(states, dtype=np.int32)
            cur[0] = 0.0
            cur_total[0] = 1
            if token_mask[k, 1]:
                cur[1] = 0.0
                cur_total[1] = 1
            last = final_states[k]
            for t in range(1, frames):
                # 每帧重启：状态 0/1 归零，允许关键词在任意帧开始
                nxt[0] = 0.0
                nxt_total[0] = 1
                nxt[1] = 0.0
                nxt_total[1] = 1
                prev_blank = blank_lp[t - 1]
                for s in range(2, last + 1):
                    if not token_mask[k, s]:
                        nxt[s] = -1e35
                        nxt_total[s] = 0
                        continue
                    if s % 2 == 0:
                        # blank 状态：只能从 blank 或前一个 blank 过来
                        best = cur[s]
                        best_total = cur_total[s]
                        if cur[s - 1] > best:
                            best = cur[s - 1]
                            best_total = cur_total[s - 1]
                        if best <= -1e30:
                            nxt[s] = -1e35
                            nxt_total[s] = 0
                            continue
                        nxt[s] = best + prev_blank
                        nxt_total[s] = best_total + 1
                    else:
                        # 词表状态：可从上一词、前一 blank、自身(重复发音)过来
                        token_lp = log_probs[t - 1, token_table[k, s]]
                        best = cur[s - 2]
                        best_total = cur_total[s - 2]
                        if cur[s - 1] > best:
                            best = cur[s - 1]
                            best_total = cur_total[s - 1]
                        if cur[s] > best:
                            best = cur[s]
                            best_total = cur_total[s]
                        if best <= -1e30:
                            nxt[s] = -1e35
                            nxt_total[s] = 0
                            continue
                        nxt[s] = best + token_lp
                        nxt_total[s] = best_total + 1
                tmp = cur
                cur = nxt
                nxt = tmp
                tmp_total = cur_total
                cur_total = nxt_total
                nxt_total = tmp_total
                best_out = cur[last]
                best_out_total = cur_total[last]
                if last - 1 >= 0 and cur[last - 1] > best_out:
                    best_out = cur[last - 1]
                    best_out_total = cur_total[last - 1]
                if best_out_total > 0 and best_out > -1e30:
                    out[k, t] = np.exp((best_out + bonus) / best_out_total)
        return out


class StreamSearchBank:
    """与 KeywordBank 同接口(score -> [K, T])，供评估脚本直接替换。"""

    def __init__(self, keyword_ids_list, blank_id=0, bonus=BONUS):
        self.bonus = bonus
        states = max(len(ids) for ids in keyword_ids_list) * 2 + 1
        count = len(keyword_ids_list)
        self.token_table = np.zeros((count, states), dtype=np.int32)
        self.token_mask = np.zeros((count, states), dtype=np.bool_)
        self.final_states = np.zeros(count, dtype=np.int32)
        for row, keyword_ids in enumerate(keyword_ids_list):
            tokens = build_keyword_tokens(keyword_ids, blank_id)
            self.token_table[row, : len(tokens)] = tokens
            self.token_mask[row, : len(tokens)] = True
            self.final_states[row] = len(tokens) - 1
        self.blank_id = blank_id

    def score(self, log_probs):
        log_probs = np.ascontiguousarray(log_probs, dtype=np.float32)
        return _fsd_batch(
            log_probs, self.token_table, self.token_mask, self.final_states, float(self.bonus)
        )
