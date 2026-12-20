"""移植校验：kwstream 移植版解码器 vs 本项目 numba 版（逐帧对齐）。

参数全部来自 config/kws_kwstream_check.yaml（load_config 读取），校验逻辑与原
check_kwstream.py 一致：在少量真实样本上比对三条分支的逐帧激活分数。
"""
import numpy as np
import torch

from KWS.task.alarm_kws.config import (
    AUDIO,
    CMVN_PATH,
    MODEL_VARIANTS,
    VOCAB_PATH,
    load_config,
)
from KWS.task.alarm_kws.dataset.data import load_cmvn, load_index, normalize, read_item_mel
from KWS.task.alarm_kws.label import keyword_to_units, load_vocab, units_to_ids
from KWS.task.alarm_kws.search.kws_stream_search import StreamSearchBank
from KWS.task.alarm_kws.search.kwstream import (
    CDCStreamingSearch,
    CTCFsdStreamingSearch,
    MFSStreamingSearch,
    RNNTStreamingSearch,
)
from KWS.task.alarm_kws.search.trans_search import score_keywords
from KWS.net.ctc.model import CTCNet

TOLERANCE = 1e-4


class RunnerCheckKwstream:
    """逐帧比对移植版 kwstream 解码器与 numba 版打分是否一致。"""

    def __init__(self, config):
        self.config = config
        config = config or {}
        self.ckpt = config.get("ckpt") or "run/ctc_small_rnnt_frozen.pt"
        self.limit = int(config.get("limit") or 4)

    def _apply_model(self, ckpt_path):
        """按 ckpt 里的 arch 重建模型并切到推理模式。"""
        vocab = load_vocab(VOCAB_PATH)
        state = torch.load(ckpt_path, map_location="cpu")
        arch = state.get("arch", "small")
        model = CTCNet(AUDIO["n_mels"], len(vocab), MODEL_VARIANTS[arch])
        model.load_state_dict(state["model"])
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        model.to(device).eval()
        print("[model] %s arch=%s rnnt=%s aux=%s"
              % (ckpt_path, arch, model.rnnt is not None, model.aux_fc is not None), flush=True)
        return model, vocab, device

    def _forward(self, model, device, mel, with_aux=False):
        """单条音频前向，返回 (ctc logits[T,V], 辅助头 logits 或 None, GRU 输出或 None)。"""
        padded = torch.from_numpy(mel).unsqueeze(0).to(device)
        need_hidden = model.rnnt is not None
        with torch.no_grad():
            if with_aux and need_hidden:
                logits, aux, hidden = model(padded, with_aux=True, with_hidden=True)
            elif with_aux:
                logits, aux = model(padded, with_aux=True)
                hidden = None
            elif need_hidden:
                logits, hidden = model(padded, with_hidden=True)
                aux = None
            else:
                logits, aux, hidden = model(padded), None, None
        aux_out = aux[0].float() if aux is not None else None
        hidden_out = hidden[0] if hidden is not None else None
        return logits[0].float(), aux_out, hidden_out

    def _clamp(self, scores):
        """numba 版用 -1e9 标记"尚未可达"的帧，等价于移植版的 0.0，比对前统一。"""
        values = np.asarray(scores, dtype=np.float64)
        return np.where(values <= -1e8, 0.0, values)

    def _compare(self, name, ported, numba, skip=1):
        """打印两条分数流的最大绝对误差，返回是否在容差内。"""
        left = np.asarray([0.0 if value == "placeholder" else float(value) for value in ported])
        right = self._clamp(numba)
        diff = float(np.abs(left[skip:] - right[skip:]).max())
        print("  %-5s max|diff|=%.3e  ported[峰值 %.4f] numba[峰值 %.4f] %s"
              % (name, diff, left.max(), right.max(),
                 "OK" if diff < TOLERANCE else "FAIL"), flush=True)
        return diff < TOLERANCE

    def _apply_record(self, record, model, vocab, device, cmvn, ctc_search, rnnt_search,
                      mfs_search, cdc_search):
        """校验单条样本的各条分支，返回是否全部在容差内。"""
        mel = normalize(torch.from_numpy(read_item_mel("eval_pos", record)), cmvn).numpy()
        logits, aux, hidden = self._forward(model, device, mel, with_aux=cdc_search is not None)
        keyword = record["keyword"]
        ids = units_to_ids(keyword_to_units(keyword), vocab)
        frames = logits.shape[0]
        targets = torch.tensor([ids], dtype=torch.long, device=device)
        lengths = torch.tensor([len(ids)], dtype=torch.long)
        lens = torch.tensor([frames], dtype=torch.long)
        print("[%s] frames=%d states=%d" % (keyword, frames, len(ids) + 1), flush=True)
        _, ctc_ported, _, _ = ctc_search(logits.unsqueeze(0), targets, lens, lengths)
        log_probs = logits.log_softmax(dim=-1).cpu().numpy().astype(np.float32)
        ctc_numba = StreamSearchBank([ids]).score(log_probs)[0]
        passed = self._compare("ctc", ctc_ported, ctc_numba)
        if hidden is not None:
            with torch.no_grad():
                joint = model.rnnt.keyword_logits(hidden, targets)
            _, rnnt_ported, _, _ = rnnt_search(joint, targets, lens, lengths)
            posteriors = joint.float().log_softmax(dim=-1)[0].cpu().numpy()
            rnnt_numba = score_keywords(
                posteriors[None], np.array([ids], dtype=np.int32),
                np.array([len(ids)], dtype=np.int32), blank=0,
            )[0]
            passed &= self._compare("rnnt", rnnt_ported, rnnt_numba)
            _, mfs_ported, _, _ = mfs_search(
                logits.unsqueeze(0), joint, targets, lens, lengths
            )
            passed &= self._compare(
                "mfs", mfs_ported, 0.5 * (self._clamp(ctc_numba) + self._clamp(rnnt_numba))
            )
        if cdc_search is not None:
            _, cdc_ported, _, _ = cdc_search(
                aux.unsqueeze(0), logits.unsqueeze(0), targets, lens, lengths
            )
            values = [0.0 if item == "placeholder" else float(item) for item in cdc_ported]
            print("  cdc   峰值 %.4f 均值 %.4f (无 numba 参照，仅确认可解码)"
                  % (max(values), float(np.mean(values))), flush=True)
        return passed

    def run(self):
        """按 YAML 参数逐条比对解码分支，全部在容差内则正常退出。"""
        model, vocab, device = self._apply_model(self.ckpt)
        cmvn = load_cmvn(CMVN_PATH)
        records = load_index("eval_pos", self.limit)
        ctc_search, rnnt_search = CTCFsdStreamingSearch(blank=0), RNNTStreamingSearch(blank=0)
        mfs_search = MFSStreamingSearch(ctc_blank=0, trans_blank=0, fusion_name="equ-dom")
        cdc_search = CDCStreamingSearch(blank=0) if model.aux_fc is not None else None
        passed = True
        for record in records:
            passed &= self._apply_record(record, model, vocab, device, cmvn, ctc_search,
                                         rnnt_search, mfs_search, cdc_search)
        print("[result] %s" % ("全部通过" if passed else "存在不一致，请检查移植"))
        raise SystemExit(0 if passed else 1)


RUNNER = RunnerCheckKwstream  # 供 KWS/train.py 统一入口按 --engine 分发


def main():
    RunnerCheckKwstream(load_config("kws_kwstream_check")).run()


if __name__ == "__main__":
    main()
