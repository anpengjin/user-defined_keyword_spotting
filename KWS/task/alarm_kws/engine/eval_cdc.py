"""CDC-KWS 复现评估：辅助头(ICTC) + 最终层(CTC) 双流打分与余弦一致性融合。

论文: Streaming Keyword Spotting Boosted by Cross-layer Discrimination Consistency
      https://arxiv.org/abs/2412.12635  (KWStreamingSearch/fusion_strategy.py cdc_vanilla)

融合公式: fused_t = (ctc_t + cos(window))/2，window = [t-l_his, t+l_fut] 帧，
cos 为两流在该窗口内激活序列的余弦相似度。
"""
import argparse
import json
import os
import random

import numpy as np
import torch

from KWS.task.alarm_kws.config import CMVN_PATH, FEATURE_DIR, KEYWORDS, RUN_DIR
from KWS.task.alarm_kws.dataset.data import load_cmvn, load_index, load_noise_bank, normalize, read_item_mel
from KWS.task.alarm_kws.search.decode_keyword import KeywordBank, pick_peaks
from KWS.task.alarm_kws.engine.eval_far import (
    MIN_GAP_FRAMES,
    PEAK_THRESHOLD,
    _apply_model,
    _apply_report,
    _iter_negative_blocks,
    _simulate_mel,
    _threshold_for_budget,
)
from KWS.task.alarm_kws.search.kws_stream_search import StreamSearchBank
from KWS.task.alarm_kws.label import keyword_to_units, units_to_ids


def _forward_aux(model, device, mels, batch_size=64):
    """批量前向，返回 (最终层 log_probs 列表, 辅助头 log_probs 列表)。"""
    lengths = [mel.shape[0] for mel in mels]
    order = np.argsort(lengths)
    finals = [None] * len(mels)
    auxes = [None] * len(mels)
    for start in range(0, len(order), batch_size):
        indices = order[start:start + batch_size]
        chunk = [mels[index] for index in indices]
        max_len = max(mel.shape[0] for mel in chunk)
        padded = torch.zeros(len(chunk), max_len, chunk[0].shape[1])
        for row, mel in enumerate(chunk):
            padded[row, :mel.shape[0]] = torch.from_numpy(mel)
        with torch.no_grad(), torch.cuda.amp.autocast(enabled=device.type == "cuda"):
            logits, aux_logits = model(padded.to(device), with_aux=True)
            final_probs = logits.float().log_softmax(dim=-1).cpu().numpy()
            aux_probs = aux_logits.float().log_softmax(dim=-1).cpu().numpy()
        out_lengths = model.logits_lengths(torch.tensor([mel.shape[0] for mel in chunk]))
        for row, index in enumerate(indices):
            keep = int(out_lengths[row])
            finals[index] = final_probs[row, :keep]
            auxes[index] = aux_probs[row, :keep]
    return finals, auxes


def _window_cosine(final, aux, l_his=0, l_fut=30):
    """逐帧滑动窗口余弦相似度(两流激活序列)。"""
    frames = final.shape[0]
    if frames == 0:
        return final
    pad_final = np.concatenate([[0.0], np.cumsum(final)])
    pad_aux = np.concatenate([[0.0], np.cumsum(aux)])
    pad_ff = np.concatenate([[0.0], np.cumsum(final * final)])
    pad_aa = np.concatenate([[0.0], np.cumsum(aux * aux)])
    pad_fa = np.concatenate([[0.0], np.cumsum(final * aux)])
    index = np.arange(frames)
    left = np.maximum(0, index - l_his)
    right = np.minimum(frames, index + l_fut + 1)
    dot = pad_fa[right] - pad_fa[left]
    norm_f = np.sqrt(np.maximum(pad_ff[right] - pad_ff[left], 1e-12))
    norm_a = np.sqrt(np.maximum(pad_aa[right] - pad_aa[left], 1e-12))
    return dot / (norm_f * norm_a + 1e-10)


def _score_streams(filler, fsd, stream_final, stream_aux):
    """返回 {名称: 置信度[K, T]}：填充、FSD、CDC 融合。"""
    final_filler = filler.score(stream_final)
    final_fsd = fsd.score(stream_final)
    aux_fsd = fsd.score(stream_aux)
    fused = np.empty_like(final_fsd)
    for index in range(final_fsd.shape[0]):
        cos = _window_cosine(final_fsd[index], aux_fsd[index])
        fused[index] = (final_fsd[index] + cos) / 2.0
    return {
        "keyword-filler(ours)": final_filler,
        "kws-fsd(X-LANCE)": final_fsd,
        "cdc-fusion(X-LANCE)": fused,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--ckpt", required=True)
    parser.add_argument("--neg-limit", type=int, default=0)
    parser.add_argument("--pos-limit", type=int, default=0)
    parser.add_argument("--targets", default="5")
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--l-his", type=int, default=0)
    parser.add_argument("--l-fut", type=int, default=30)
    args = parser.parse_args()

    random.seed(args.seed)
    np.random.seed(args.seed)
    if not os.path.exists(os.path.join(FEATURE_DIR, "eval_neg", "index.jsonl")):
        raise SystemExit("缺少负样本特征包")

    model, vocab, device = _apply_model(args.ckpt)
    if model.aux_fc is None:
        raise SystemExit("该 ckpt 没有辅助头，请用 arch=small_cdc 训练的模型")
    cmvn = load_cmvn(CMVN_PATH)
    noise_bank = load_noise_bank()
    keyword_ids = [units_to_ids(keyword_to_units(word), vocab) for word in KEYWORDS]
    filler = KeywordBank(keyword_ids)
    fsd = StreamSearchBank(keyword_ids)
    records = load_index("eval_neg", args.neg_limit)
    targets = [float(value) for value in args.targets.split(",")]
    names = ["keyword-filler(ours)", "kws-fsd(X-LANCE)", "cdc-fusion(X-LANCE)"]

    rng = random.Random(args.seed)
    values = {name: [[] for _ in KEYWORDS] for name in names}
    frames = {name: [[] for _ in KEYWORDS] for name in names}
    offset = 0
    for block_index, block in enumerate(_iter_negative_blocks(records, args.neg_limit)):
        mels = []
        for record in block:
            mel = read_item_mel("eval_neg", record)
            mel = normalize(torch.from_numpy(_simulate_mel(mel, rng, noise_bank)), cmvn).numpy()
            mels.append(mel)
        finals, auxes = _forward_aux(model, device, mels)
        block_frames = sum(item.shape[0] for item in finals)
        scores = _score_streams(filler, fsd,
                                np.concatenate(finals, axis=0), np.concatenate(auxes, axis=0))
        for name, confidence in scores.items():
            for index in range(len(KEYWORDS)):
                peaks = pick_peaks(confidence[index], PEAK_THRESHOLD, MIN_GAP_FRAMES)
                values[name][index].extend(confidence[index][peaks].tolist())
                frames[name][index].extend((peaks + offset).tolist())
        offset += block_frames
        if device.type == "cuda":
            torch.cuda.empty_cache()
        if block_index % 5 == 0:
            print("[neg] 块 %d: 累计 %.1f 小时" % (block_index, offset / 360000.0), flush=True)
    hours = offset / 360000.0

    pos_records = load_index("eval_pos", args.pos_limit)
    pos_rng = random.Random(2027)
    pos_mels = []
    for record in pos_records:
        mel = read_item_mel("eval_pos", record)
        mel = normalize(torch.from_numpy(_simulate_mel(mel, pos_rng, noise_bank)), cmvn).numpy()
        pos_mels.append(mel)
    pos_finals, pos_auxes = _forward_aux(model, device, pos_mels)
    pos_scores = {name: np.zeros((len(pos_records), len(KEYWORDS)), dtype=np.float32)
                  for name in names}
    for index in range(len(pos_records)):
        scores = _score_streams(filler, fsd, pos_finals[index], pos_auxes[index])
        for name, confidence in scores.items():
            pos_scores[name][index] = confidence.max(axis=1)
    pos_labels = np.array(
        [KEYWORDS.index(record["keyword"]) if record.get("keyword") in KEYWORDS else -1
         for record in pos_records]
    )
    print("[eval] 正样本 %d 条, 负样本时长 %.1f h" % (len(pos_labels), hours), flush=True)

    summary = {}
    for name in names:
        print("\n" + "=" * 72)
        print("[decoder] %s" % name)
        _apply_report(values[name], frames[name], hours, pos_scores[name], pos_labels, targets)
        for target in targets:
            budget = target / len(KEYWORDS) * hours / 24.0
            thresholds = [_threshold_for_budget(v, budget) for v in values[name]]
            recalls = [
                float((pos_scores[name][pos_labels == index, index] >= thresholds[index]).mean())
                for index in range(len(KEYWORDS))
                if pos_scores[name][pos_labels == index, index].size
            ]
            summary.setdefault(name, {})["FA24<=%.0f" % target] = round(
                float(np.nanmean(recalls)), 4
            )
    print("\n=== 汇总 ===")
    for name, items in summary.items():
        for key, value in items.items():
            print("%-22s %-10s 平均召回 %.3f" % (name, key, value))
    out = os.path.join(RUN_DIR, "cdc_cmp_%s.json"
                       % os.path.splitext(os.path.basename(args.ckpt))[0])
    with open(out, "w", encoding="utf-8") as handle:
        json.dump({"ckpt": args.ckpt, "neg_limit": args.neg_limit, "pos_limit": args.pos_limit,
                   "l_his": args.l_his, "l_fut": args.l_fut,
                   "hours": round(hours, 3), "summary": summary}, handle,
                  ensure_ascii=False, indent=2)
    print("[out] %s" % out, flush=True)


if __name__ == "__main__":
    main()
