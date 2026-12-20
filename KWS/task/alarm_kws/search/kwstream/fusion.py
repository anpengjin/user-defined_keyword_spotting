"""两路分数融合策略（移植自 fusion_strategy.py）。

与原实现的差异（原实现在 CDC 分支上有两处 bug，这里修正并注明）：
  1. `cdc_vanilla` / `cdc_zero` 的 `return` 写在 for 循环体内，实际只输出第 0 帧；
  2. `scores[t] != PH` 在分数为 torch.Tensor 时会抛异常；本移植统一用 Python float，
     并把 PH 视为 0.0（等价于原实现 `_cosine_similarity` 里的 EPS 处理）。
"""
import math

PH = "placeholder"
EPS = 1e-10


class FusionStrategy:
    """支持 trans-dom / ctc-dom / equ-dom / cdc-zero / cdc-last / cdc-vanilla。"""

    def __init__(self, fusion_name, fusion_conf=None):
        self.fusion_conf = dict(fusion_conf or {"l_his": 0, "l_fut": 30})
        self._call_dict = {
            "trans-dom": self.trans_dom,
            "ctc-dom": self.ctc_dom,
            "equ-dom": self.equ_dom,
            "cdc-zero": self.cdc_zero,
            "cdc-last": self.cdc_last,
            "cdc-vanilla": self.cdc_vanilla,
        }
        if fusion_name not in self._call_dict:
            raise ValueError("未知融合方式: %s" % fusion_name)
        self.fusion_name = fusion_name

    def __call__(self, trans_scores, ctc_scores):
        """第一路一般是 Transducer/主路分数，第二路是 CTC/辅助路分数。"""
        if len(trans_scores) != len(ctc_scores):
            raise ValueError("两路分数长度不一致: %d vs %d" % (len(trans_scores), len(ctc_scores)))
        return self._call_dict[self.fusion_name](trans_scores, ctc_scores)

    def trans_dom(self, trans_scores, ctc_scores):
        """Transducer 主导：有 Transducer 分数就用它，缺失时才退回 CTC。"""
        return [
            trans if trans != PH else ctc for trans, ctc in zip(trans_scores, ctc_scores)
        ]

    def ctc_dom(self, trans_scores, ctc_scores):
        """CTC 主导：有 CTC 分数就用它，缺失时才退回 Transducer。"""
        return [
            ctc if ctc != PH else trans for trans, ctc in zip(trans_scores, ctc_scores)
        ]

    def equ_dom(self, trans_scores, ctc_scores):
        """等权平均；任一路缺失时直接用另一路。"""
        scores = []
        for trans, ctc in zip(trans_scores, ctc_scores):
            if trans == PH and ctc == PH:
                scores.append(PH)
            elif trans == PH:
                scores.append(ctc)
            elif ctc == PH:
                scores.append(trans)
            else:
                scores.append((trans + ctc) / 2)
        return scores

    def cdc_vanilla(self, ctc_scores, ictc_scores):
        """CDC-KWS：CTC 分数与"ICTC/CTC 滑窗余弦一致性"的均值。"""
        total = len(ctc_scores)
        scores = []
        for t in range(total):
            left = max(0, t - self.fusion_conf["l_his"])
            right = min(total - 1, t + self.fusion_conf["l_fut"])
            similarity = self._cosine(ctc_scores[left:right], ictc_scores[left:right])
            scores.append((self._as_score(ctc_scores[t]) + similarity) / 2)
        return scores

    def cdc_zero(self, trans_scores, ctc_scores):
        """MFA-KWS：用滑窗一致性作为 CTC 分支的权重，PH 记 0。"""
        total = len(trans_scores)
        scores = []
        for t in range(total):
            left = max(0, t - self.fusion_conf["l_his"])
            right = min(total - 1, t + self.fusion_conf["l_fut"])
            weight = self._cosine(ctc_scores[left:right], trans_scores[left:right])
            trans = self._as_score(trans_scores[t])
            ctc = self._as_score(ctc_scores[t])
            scores.append((trans + weight * ctc) / (1.0 + weight))
        return scores

    def cdc_last(self, trans_scores, ctc_scores):
        """先用"上一个非 PH 分数"填补占位符，再做 cdc_zero。"""
        return self.cdc_zero(self._apply_padding(trans_scores), self._apply_padding(ctc_scores))

    def _apply_padding(self, scores):
        padded = list(scores)
        previous = EPS
        for index, score in enumerate(padded):
            if score == PH:
                padded[index] = previous
            else:
                previous = score
        return padded

    @staticmethod
    def _as_score(score):
        """PH 视为 0 分参与数值计算。"""
        return 0.0 if score == PH else float(score)

    @classmethod
    def _cosine(cls, left, right):
        """两段分数的余弦相似度；PH 记 EPS，长度不等时按较短的截断。"""
        first = [EPS if value == PH else float(value) for value in left]
        second = [EPS if value == PH else float(value) for value in right]
        size = min(len(first), len(second))
        if size == 0:
            return 0.0
        dot = sum(a * b for a, b in zip(first[:size], second[:size]))
        norm_first = math.sqrt(sum(a * a for a in first[:size]))
        norm_second = math.sqrt(sum(b * b for b in second[:size]))
        return dot / (norm_first * norm_second + EPS)
