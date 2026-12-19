"""流式演示：模拟盒端 0.2s 分块推理 + 关键词-填充检测，打印触发结果。

用法:
    python stream_demo.py --wav xxx.wav                # 检测 18 个关键词
    python stream_demo.py --wav xxx.wav --keyword 救命  # 只测单个关键词
"""
import argparse

import numpy as np
import torch

from KWS.task.alarm_kws.config import AUDIO, CKPT_PATH, CMVN_PATH, KEYWORDS, MODEL_VARIANTS, VOCAB_PATH
from KWS.task.alarm_kws.dataset.data import LogMel, load_cmvn, normalize
from KWS.task.alarm_kws.search.decode_keyword import KeywordBank
from KWS.net.ctc.model import CTCNet, StreamingCTC
from KWS.task.alarm_kws.label import keyword_to_units, load_vocab, units_to_ids


def _apply_frames_per_chunk(chunk_seconds, hop_seconds):
    """每秒帧数 -> 每块帧数。"""
    return max(1, int(round(chunk_seconds / hop_seconds)))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--wav", required=True)
    parser.add_argument("--keyword", default="all", help="all 或单个关键词")
    parser.add_argument("--threshold", type=float, default=-0.30)
    parser.add_argument("--chunk", type=float, default=2.0, help="流式块长(秒)")
    parser.add_argument("--ckpt", default=CKPT_PATH, help="声学模型 ckpt 路径")
    args = parser.parse_args()

    import soundfile as sf

    data, sample_rate = sf.read(args.wav, dtype="float32")
    wav = torch.from_numpy(data).float()
    if wav.dim() > 1:
        wav = wav.mean(dim=1)
    wav = torchaudio_resample(wav, sample_rate)

    vocab = load_vocab(VOCAB_PATH)
    state = torch.load(args.ckpt, map_location="cpu")
    arch = state.get("arch", "small")
    model = CTCNet(AUDIO["n_mels"], len(vocab), MODEL_VARIANTS[arch]).eval()
    model.load_state_dict(state["model"])
    cmvn = load_cmvn(CMVN_PATH)

    mel = normalize(LogMel()(wav.unsqueeze(0)), cmvn)
    frames_per_chunk = _apply_frames_per_chunk(args.chunk, AUDIO["hop_length"] / AUDIO["sample_rate"])
    streaming = StreamingCTC(model, chunk_frames=frames_per_chunk)
    keywords = KEYWORDS if args.keyword == "all" else [args.keyword]
    bank = KeywordBank([units_to_ids(keyword_to_units(word), vocab) for word in keywords])

    collected = []

    def consume(logits):
        """把一块 logits 并入滚动窗口并输出触发。"""
        if logits is None:
            return
        log_probs = logits.log_softmax(dim=-1).numpy()
        collected.append(log_probs)
        window = np.concatenate(collected[-150:], axis=0)
        confidence = bank.score(window)
        row, frame = np.unravel_index(int(confidence.argmax()), confidence.shape)
        if confidence[row, frame] >= args.threshold:
            print("[trigger] %s conf=%.3f" % (keywords[row], confidence[row, frame]))

    for start in range(0, mel.shape[0], frames_per_chunk):
        chunk = mel[start : start + frames_per_chunk]
        consume(streaming.process_chunk(chunk))
    consume(streaming.flush())
    print("[done] 处理 %.2f 秒音频" % (wav.shape[0] / AUDIO["sample_rate"]))


def torchaudio_resample(wav, sample_rate):
    """统一到 16k 单声道。"""
    if sample_rate == AUDIO["sample_rate"]:
        return wav
    import torchaudio

    return torchaudio.functional.resample(
        wav.unsqueeze(0), sample_rate, AUDIO["sample_rate"]
    ).squeeze(0)


if __name__ == "__main__":
    main()
