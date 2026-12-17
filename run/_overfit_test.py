"""诊断：固定 8 条数据上过拟合，比较 small/large 与 fp16/fp32 的收敛能力。"""
import sys
import time

import torch

from config import AUDIO, CMVN_PATH, MODEL_VARIANTS, VOCAB_PATH
from dataset import FeatureDataset, collate_batch, load_cmvn, load_noise_bank
from model import CTCNet
from pinyin_units import load_vocab


def run(arch, amp, steps=60, lr=1e-3, longest=False):
    """在固定小批上训练 steps 步，打印 loss 与 scaler 缩放因子。"""
    vocab = load_vocab(VOCAB_PATH)
    dataset = FeatureDataset(
        "train", cmvn=load_cmvn(CMVN_PATH), train=True, noise_bank=load_noise_bank()
    )
    order = sorted(range(min(3000, len(dataset))), key=lambda i: dataset.records[i]["frames"])
    picked = order[-8:] if longest else order[:8]
    batch = collate_batch([dataset[i] for i in picked])
    model = CTCNet(AUDIO["n_mels"], len(vocab), MODEL_VARIANTS[arch]).cuda()
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr)
    scaler = torch.cuda.amp.GradScaler(enabled=amp)
    criterion = torch.nn.CTCLoss(blank=0, zero_infinity=True)
    mel, lengths, labels, target_lengths = batch
    mel, labels, target_lengths = mel.cuda(), labels.cuda(), target_lengths.cuda()
    started = time.time()
    for step in range(steps):
        with torch.cuda.amp.autocast(enabled=amp):
            logits = model(mel)
        log_probs = logits.log_softmax(dim=-1).float().transpose(0, 1)
        loss = criterion(log_probs, labels, model.logits_lengths(lengths), target_lengths)
        optimizer.zero_grad(set_to_none=True)
        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()
        if step % 15 == 0 or step == steps - 1:
            print("%s amp=%s step=%d loss=%.3f scale=%.0f"
                  % (arch, amp, step, float(loss), scaler.get_scale()), flush=True)
    print("%s amp=%s 用时 %.1fs" % (arch, amp, time.time() - started), flush=True)


if __name__ == "__main__":
    arch = sys.argv[1] if len(sys.argv) > 1 else "large"
    amp = (sys.argv[2] if len(sys.argv) > 2 else "1") == "1"
    longest = len(sys.argv) > 3 and sys.argv[3] == "longest"
    run(arch, amp, longest=longest)
