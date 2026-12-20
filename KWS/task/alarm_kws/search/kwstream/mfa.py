"""CTC 与 Transducer 的双路搜索（移植自 MFA/mfa_streaming_search.py、mfs_streaming_search.py）。

MFS = CTC + RNN-T（帧同步），MFA = CTC + TDT（帧异步，需要 t2skip）。
与原实现的差异：原 MFA 构造 TDT 搜索时漏传 durations、且未调用 super().__init__，
这里补齐；融合改用修正后的 FusionStrategy（见 fusion.py）。
"""
from KWS.task.alarm_kws.search.kwstream.base import KWSBaseSearch
from KWS.task.alarm_kws.search.kwstream.ctc import CTCPsdStreamingSearch
from KWS.task.alarm_kws.search.kwstream.fusion import FusionStrategy
from KWS.task.alarm_kws.search.kwstream.transducer import RNNTStreamingSearch, TDTStreamingSearch


class MFSStreamingSearch(KWSBaseSearch):
    """CTC + RNN-T 双路：CTC 走上文示例的 PSD 搜索，RNN-T 走 Transducer 搜索。"""

    def __init__(self, ctc_blank=0, trans_blank=0, fusion_name="equ-dom", fusion_conf=None):
        super().__init__(ctc_blank)
        self.ctc_search = CTCPsdStreamingSearch(ctc_blank)
        self.trans_search = RNNTStreamingSearch(trans_blank)
        self.fusion_strategy = FusionStrategy(fusion_name, fusion_conf)

    def forward(self, ctc_logits, trans_logits, targets, logits_lens, target_lens):
        """ctc_logits: [1, T, V]；trans_logits: [1, T, U+1, V]，blank 需在词表内。"""
        _, ctc_alpha, _, _ = self.ctc_search(ctc_logits, targets, logits_lens, target_lens)
        log_prob, trans_alpha, start, total = self.trans_search(
            trans_logits, targets, logits_lens, target_lens
        )
        return log_prob, self.fusion_strategy(trans_alpha, ctc_alpha), start, total


class MFAStreamingSearch(KWSBaseSearch):
    """CTC + TDT 双路（帧异步），需外部传入 durations 与逐帧 t2skip。"""

    def __init__(self, durations, ctc_blank=0, trans_blank=0, fusion_name="equ-dom",
                 fusion_conf=None):
        super().__init__(ctc_blank)
        self.ctc_search = CTCPsdStreamingSearch(ctc_blank)
        self.trans_search = TDTStreamingSearch(durations, trans_blank)
        self.fusion_strategy = FusionStrategy(fusion_name, fusion_conf)

    def forward(self, ctc_logits, trans_logits, targets, logits_lens, target_lens, t2skip=None):
        """trans_logits 末 len(durations) 维是时长后验，t2skip 由 TDT 贪心搜索给出。"""
        _, ctc_alpha, _, _ = self.ctc_search(ctc_logits, targets, logits_lens, target_lens)
        log_prob, trans_alpha, start, total = self.trans_search(
            trans_logits, targets, logits_lens, target_lens, t2skip
        )
        return log_prob, self.fusion_strategy(trans_alpha, ctc_alpha), start, total
