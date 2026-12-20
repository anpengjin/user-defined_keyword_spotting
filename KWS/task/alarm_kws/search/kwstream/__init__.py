"""KWStreamingSearch 解码器的内部移植版（Apache-2.0，原仓库只给解码、不给模型）。

来源: https://github.com/x-lance/kwstreamingsearch
论文: TDT-KWS (arXiv:2403.13332) / CDC-KWS (arXiv:2412.12635) / MFA-KWS (arXiv:2505.19577)

目录对应关系：
    base.py        KWSBaseSearch（打分后处理：+bonus → 超时置零 → 按步数归一化 → exp）
    ctc.py         CTCFsdStreamingSearch / CTCPsdStreamingSearch
    transducer.py  RNNTStreamingSearch / TDTStreamingSearch
    fusion.py      FusionStrategy（trans-dom / ctc-dom / equ-dom / cdc-*）
    cdc.py         CDCStreamingSearch（ICTC + CTC 两层一致性融合）
    mfa.py         MFAStreamingSearch（CTC + TDT）/ MFSStreamingSearch（CTC + RNN-T）

配套的模型与训练在本仓库：
    KWS/net/ctc/model.py     CTCNet（small_cdc 有卷积后辅助头 ICTC）
    KWS/net/ctc/rnnt.py      RNNTHead（预测网络 + 联合网络）
    KWS/task/alarm_kws/engine/runner_ctc_baseline.py   train 段 aux_weight（CDC）/ rnnt_weight（RNN-T）

注意：这里保留逐帧 Python 循环以对齐原实现，只适合小样本冒烟与校验；
全量评测请用 numba 版（search/kws_stream_search.py、search/trans_search.py）。
"""
from KWS.task.alarm_kws.search.kwstream.base import BONUS, PH, TIMEOUT, KWSBaseSearch
from KWS.task.alarm_kws.search.kwstream.cdc import CDCStreamingSearch
from KWS.task.alarm_kws.search.kwstream.ctc import CTCFsdStreamingSearch, CTCPsdStreamingSearch
from KWS.task.alarm_kws.search.kwstream.fusion import FusionStrategy
from KWS.task.alarm_kws.search.kwstream.mfa import MFAStreamingSearch, MFSStreamingSearch
from KWS.task.alarm_kws.search.kwstream.transducer import RNNTStreamingSearch, TDTStreamingSearch

__all__ = [
    "BONUS",
    "PH",
    "TIMEOUT",
    "KWSBaseSearch",
    "CDCStreamingSearch",
    "CTCFsdStreamingSearch",
    "CTCPsdStreamingSearch",
    "FusionStrategy",
    "MFAStreamingSearch",
    "MFSStreamingSearch",
    "RNNTStreamingSearch",
    "TDTStreamingSearch",
]
