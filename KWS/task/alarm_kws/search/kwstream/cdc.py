"""CDC-KWS 的两层一致性搜索（移植自 CTC/cdc_streaming_search.py）。

ICASSP 2025: Streaming Keyword Spotting Boosted by Cross-layer Discrimination Consistency
最终分数 = 融合(CTC 最终层分数, 卷积层辅助头 ICTC 分数)，一致性用滑窗余弦衡量。

与原实现的差异：原 `__init__` 调用 `super().__init__()` 时漏传 blank，
这里显式传入；融合改用修正后的 FusionStrategy（见 fusion.py）。
"""
from KWS.task.alarm_kws.search.kwstream.base import KWSBaseSearch
from KWS.task.alarm_kws.search.kwstream.ctc import CTCFsdStreamingSearch
from KWS.task.alarm_kws.search.kwstream.fusion import FusionStrategy


class CDCStreamingSearch(KWSBaseSearch):
    """两层 CTC 解码 + CDC 融合，对应 arch=small_cdc（卷积层后带 aux_fc）。"""

    def __init__(self, cdc_conf=None, blank=0, fusion_name="cdc-vanilla"):
        super().__init__(blank)
        self.ctc_streaming_decode = CTCFsdStreamingSearch(blank=blank)
        self.fusion_strategy = FusionStrategy(fusion_name, cdc_conf)

    def forward(self, inter_logits, final_logits, targets, logits_lens, target_lens):
        """inter_logits 为辅助头(ICTC)、final_logits 为最终层，均为 [1, T, V]。"""
        _, inter_alpha, _, _ = self.ctc_streaming_decode(
            inter_logits, targets, logits_lens, target_lens
        )
        log_prob, final_alpha, start, total = self.ctc_streaming_decode(
            final_logits, targets, logits_lens, target_lens
        )
        return log_prob, self.fusion_strategy(final_alpha, inter_alpha), start, total
