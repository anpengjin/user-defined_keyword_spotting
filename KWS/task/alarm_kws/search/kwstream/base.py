"""关键词流式搜索的基类（移植自 base_search.py）。

与原实现的差异：
  1. 原 `postprocessing` 用了未定义的 `self.device`，且把分数包成 torch.Tensor，
     下游融合策略再用 `!= PH` 比较张量会抛异常；这里统一返回 Python float。
  2. 原实现里 `total_tlist[t] == 0`（首帧、状态不可达）在纯 Python 下会除零，
     这里直接返回 0.0，等价于 torch 的 exp(-inf)。
"""
import math

PH = "placeholder"  # 占位符：该帧没有可用的激活分数
BONUS = 3.5         # 命中加分，降低对长路径的惩罚
TIMEOUT = 100       # 最优路径步数上限，超过即判为"拖太久"置零


class KWSBaseSearch:
    """关键词流式搜索基类：子类实现 forward / streaming_search。"""

    def __init__(self, blank=0):
        self.blank = blank

    def forward(self, logits, targets, logits_lens, target_lens):
        raise NotImplementedError

    def streaming_search(self, posteriors, targets, logits_lens, target_lens):
        raise NotImplementedError

    def __call__(self, *args, **kwargs):
        return self.forward(*args, **kwargs)

    def postprocessing(self, logscores, total_tlist, bonus=BONUS, timeout=TIMEOUT):
        """加分 -> 超时置零 -> 按最优路径步数归一化 -> 指数映射。"""
        scores = []
        for score, steps in zip(logscores, total_tlist):
            if score == PH or steps == PH:
                scores.append(PH)
                continue
            if steps > timeout or steps <= 0:
                scores.append(0.0)
                continue
            scores.append(math.exp((float(score) + bonus) / steps))
        return scores
