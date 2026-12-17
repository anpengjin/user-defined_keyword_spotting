"""关键词-填充(keyword-filler)解码：在声韵母后验流上做 Viterbi 打分。

置信度 = (关键词路径得分 - 逐帧基线)/路径帧数，与关键词长度无关，便于统一阈值。
基线可选:
    max   - 每帧最大后验(推荐，等价于归一化后验，负样本区分度更高)
    blank - CTC blank 后验
DP 状态数固定为 2*L+1，逐帧常数开销，适合盒端实现。
"""
import numpy as np

try:
    from numba import njit

    HAS_NUMBA = True
except Exception:  # pragma: no cover
    HAS_NUMBA = False


def build_keyword_tokens(keyword_ids, blank_id=0):
    """关键词单元序列 -> 交错 blank 的 CTC 状态序列。"""
    tokens = [blank_id]
    for unit_id in keyword_ids:
        tokens.append(int(unit_id))
        tokens.append(blank_id)
    return np.asarray(tokens, dtype=np.int32)


def _skip_mask(tokens, blank_id=0):
    """CTC 跳转掩码：允许跳过间隔为 blank 的重复单元。"""
    mask = np.zeros(len(tokens), dtype=np.bool_)
    for index in range(2, len(tokens)):
        if tokens[index] != blank_id and tokens[index - 2] != blank_id:
            if tokens[index] != tokens[index - 2]:
                mask[index] = True
    return mask


if HAS_NUMBA:

    @njit(cache=True)
    def _viterbi_scores(log_probs, tokens, skip_mask, frame_baseline):
        """逐帧 Viterbi，返回 (置信度, 路径帧数)。"""
        frames = log_probs.shape[0]
        states = tokens.shape[0]
        confidence = np.full(frames, -1e9, dtype=np.float32)
        span = np.zeros(frames, dtype=np.int32)
        score = np.full(states, -1e9, dtype=np.float32)
        length = np.zeros(states, dtype=np.int32)
        score[0] = log_probs[0, tokens[0]]
        length[0] = 1
        if states > 1:
            score[1] = log_probs[0, tokens[1]]
            length[1] = 1
        baseline_cum = np.zeros(frames + 1, dtype=np.float64)
        for t in range(frames):
            baseline_cum[t + 1] = baseline_cum[t] + frame_baseline[t]
        final_state = states - 1
        for t in range(1, frames):
            new_score = np.full(states, -1e9, dtype=np.float32)
            new_length = np.zeros(states, dtype=np.int32)
            for s in range(states):
                best = score[s]
                best_len = length[s]
                if s > 0 and score[s - 1] > best:
                    best = score[s - 1]
                    best_len = length[s - 1]
                if s > 1 and skip_mask[s] and score[s - 2] > best:
                    best = score[s - 2]
                    best_len = length[s - 2]
                if best <= -1e8:
                    continue
                new_score[s] = best + log_probs[t, tokens[s]]
                new_length[s] = best_len + 1
            score = new_score
            length = new_length
            if score[final_state] > -1e8:
                used = length[final_state]
                baseline = baseline_cum[t + 1] - baseline_cum[t + 1 - used]
                confidence[t] = (score[final_state] - baseline) / used
                span[t] = used
        return confidence, span

else:

    def _viterbi_scores(log_probs, tokens, skip_mask, frame_baseline):
        """纯 numpy 后备实现(慢，仅用于无 numba 环境)。"""
        frames, states = log_probs.shape[0], tokens.shape[0]
        confidence = np.full(frames, -1e9, dtype=np.float32)
        span = np.zeros(frames, dtype=np.int32)
        score = np.full(states, -1e9, dtype=np.float32)
        length = np.zeros(states, dtype=np.int32)
        score[0], length[0] = log_probs[0, tokens[0]], 1
        if states > 1:
            score[1], length[1] = log_probs[0, tokens[1]], 1
        baseline_cum = np.concatenate([[0.0], np.cumsum(frame_baseline)])
        for t in range(1, frames):
            stay = score
            advance = np.concatenate([[-1e9], score[:-1]])
            skip = np.full(states, -1e9, dtype=np.float32)
            valid = np.where(skip_mask)[0]
            skip[valid] = score[valid - 2]
            stack = np.stack([stay, advance, skip])
            best = stack.max(axis=0)
            choice = stack.argmax(axis=0)
            best_len = np.where(
                choice == 0, length,
                np.where(choice == 1, np.concatenate([[0], length[:-1]]),
                         np.concatenate([[0, 0], length[:-2]])),
            )
            score = best + log_probs[t, tokens]
            length = best_len + 1
            used = int(length[-1])
            baseline = baseline_cum[t + 1] - baseline_cum[t + 1 - used]
            confidence[t] = (score[-1] - baseline) / used
            span[t] = used
        return confidence, span


class KeywordFiller:
    """封装关键词配置与打分，供评估/流式演示共用。"""

    def __init__(self, keyword_ids, blank_id=0, baseline="max"):
        self.tokens = build_keyword_tokens(keyword_ids, blank_id)
        self.skip_mask = _skip_mask(self.tokens, blank_id)
        self.blank_id = blank_id
        self.baseline = baseline

    def _frame_baseline(self, log_probs):
        """逐帧基线：最大后验或 blank 后验。"""
        if self.baseline == "blank":
            return log_probs[:, self.blank_id]
        return log_probs.max(axis=1)

    def score(self, log_probs):
        """log_probs: [T, U] -> (confidence[T], span[T])"""
        log_probs = np.ascontiguousarray(log_probs, dtype=np.float32)
        baseline = np.ascontiguousarray(self._frame_baseline(log_probs), dtype=np.float32)
        return _viterbi_scores(log_probs, self.tokens, self.skip_mask, baseline)


if HAS_NUMBA:

    @njit(cache=True)
    def _viterbi_batch(log_probs, token_table, mask_table, token_mask, frame_baseline, final_states):
        """多关键词 Viterbi：token_table[K, S]，无效状态用 token_mask 屏蔽。

        注意：numba 0.59 的 parallel=True 在此嵌套状态循环上会给出错误结果，
        这里保持串行；单次调用开销仍远低于 GPU 前向。
        """
        n_kw, states = token_table.shape
        frames = log_probs.shape[0]
        out = np.full((n_kw, frames), -1e9, dtype=np.float32)
        for k in range(n_kw):
            score = np.full(states, -1e9, dtype=np.float32)
            next_score = np.full(states, -1e9, dtype=np.float32)
            length = np.zeros(states, dtype=np.int32)
            next_length = np.zeros(states, dtype=np.int32)
            score[0] = log_probs[0, token_table[k, 0]]
            length[0] = 1
            if states > 1 and token_mask[k, 1]:
                score[1] = log_probs[0, token_table[k, 1]]
                length[1] = 1
            last = final_states[k]
            for t in range(1, frames):
                for s in range(states):
                    next_score[s] = -1e9
                    next_length[s] = 0
                for s in range(states):
                    if not token_mask[k, s]:
                        continue
                    best = score[s]
                    best_len = length[s]
                    if s > 0 and score[s - 1] > best:
                        best = score[s - 1]
                        best_len = length[s - 1]
                    if s > 1 and mask_table[k, s] and score[s - 2] > best:
                        best = score[s - 2]
                        best_len = length[s - 2]
                    if best <= -1e8:
                        continue
                    next_score[s] = best + log_probs[t, token_table[k, s]]
                    next_length[s] = best_len + 1
                score, next_score = next_score, score
                length, next_length = next_length, length
                used = length[last]
                if score[last] > -1e8 and used > 0:
                    baseline = 0.0
                    for i in range(t + 1 - used, t + 1):
                        baseline += frame_baseline[i]
                    out[k, t] = (score[last] - baseline) / used
        return out


class KeywordBank:
    """一次前向同时给多个关键词打分(评估与整机 FA 统计用)。"""

    def __init__(self, keyword_ids_list, blank_id=0, baseline="max"):
        self.blank_id = blank_id
        self.baseline = baseline
        self.states = max(len(ids) for ids in keyword_ids_list) * 2 + 1
        count = len(keyword_ids_list)
        self.token_table = np.zeros((count, self.states), dtype=np.int32)
        self.mask_table = np.zeros((count, self.states), dtype=np.bool_)
        self.token_mask = np.zeros((count, self.states), dtype=np.bool_)
        self.final_states = np.zeros(count, dtype=np.int32)
        for row, keyword_ids in enumerate(keyword_ids_list):
            tokens = build_keyword_tokens(keyword_ids, blank_id)
            skip = _skip_mask(tokens, blank_id)
            self.token_table[row, : len(tokens)] = tokens
            self.mask_table[row, : len(tokens)] = skip
            self.token_mask[row, : len(tokens)] = True
            self.final_states[row] = len(tokens) - 1

    def score(self, log_probs):
        """log_probs: [T, U] -> confidence[K, T]"""
        log_probs = np.ascontiguousarray(log_probs, dtype=np.float32)
        if self.baseline == "blank":
            baseline = np.ascontiguousarray(log_probs[:, self.blank_id], dtype=np.float32)
        else:
            baseline = np.ascontiguousarray(log_probs.max(axis=1), dtype=np.float32)
        if HAS_NUMBA:
            return _viterbi_batch(
                log_probs, self.token_table, self.mask_table, self.token_mask,
                baseline, self.final_states,
            )
        confidences = []
        for row in range(self.token_table.shape[0]):
            valid = int(self.token_mask[row].sum())
            tokens = np.ascontiguousarray(self.token_table[row, :valid])
            skip = np.ascontiguousarray(self.mask_table[row, :valid])
            confidence, _span = _viterbi_scores(log_probs, tokens, skip, baseline)
            confidences.append(confidence)
        return np.stack(confidences)


def pick_peaks(confidence, threshold, min_gap_frames):
    """阈值 + 局部峰值 + 最小间隔抑制，返回触发帧索引。"""
    above = np.where(confidence >= threshold)[0]
    if above.size == 0:
        return above
    peaks = []
    last_frame = -min_gap_frames - 1
    order = above[np.argsort(confidence[above])[::-1]]
    for frame in order:
        if frame - last_frame < min_gap_frames:
            continue
        peaks.append(int(frame))
        last_frame = frame
    return np.asarray(sorted(peaks))


def greedy_decode(log_probs, vocab_id_to_unit):
    """贪心 CTC 解码为单元串，用于二阶段文本校验。"""
    best = log_probs.argmax(axis=1)
    units = []
    previous = -1
    for index in best:
        if index != previous and index != 0:
            units.append(vocab_id_to_unit.get(int(index), "?"))
        previous = index
    return units


def _edit_distance(seq_a, seq_b):
    """标准编辑距离(插入/删除/替换)。"""
    rows, cols = len(seq_a), len(seq_b)
    table = [[0] * (cols + 1) for _ in range(rows + 1)]
    for row in range(rows + 1):
        table[row][0] = row
    for col in range(cols + 1):
        table[0][col] = col
    for row in range(1, rows + 1):
        for col in range(1, cols + 1):
            cost = 0 if seq_a[row - 1] == seq_b[col - 1] else 1
            table[row][col] = min(
                table[row - 1][col] + 1,
                table[row][col - 1] + 1,
                table[row - 1][col - 1] + cost,
            )
    return table[rows][cols]


def _best_substring_distance(decoded, keyword_units):
    """解码串与关键词的最小编辑距离(允许前后有多余单元)。"""
    target_len = len(keyword_units)
    best = 10 ** 6
    if not decoded:
        return best
    for start in range(len(decoded)):
        for length in (target_len - 1, target_len, target_len + 1):
            if length <= 0 or start + length > len(decoded):
                continue
            distance = _edit_distance(decoded[start : start + length], keyword_units)
            if distance < best:
                best = distance
    return best


def verify_segment(log_probs, end_frame, keyword_units, id_to_unit, left=70, right=15):
    """二阶段校验：在候选点前后固定窗口解码，要求关键词子串编辑距离<=1。"""
    total = log_probs.shape[0]
    start = max(0, end_frame - left)
    stop = min(total, end_frame + right)
    if stop - start < 6:
        return False
    decoded = greedy_decode(log_probs[start:stop], id_to_unit)
    return _best_substring_distance(decoded, keyword_units) <= 1
