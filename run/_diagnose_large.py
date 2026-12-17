"""诊断：真实全量 loader 下比较 small/large 的 loss、梯度范数与 AMP scale。"""
import sys

import torch

from config import AUDIO, CMVN_PATH, MODEL_VARIANTS, TRAIN, VOCAB_PATH
from dataset import load_cmvn, load_noise_bank
from model import CTCNet
from pinyin_units import load_vocab
from train_ctc import ARCH_TRAIN, _apply_loader


def run(arch, steps=200, lr=4e-4, dtype="float16"):
    """跑 steps 步并打印 loss/梯度范数/AMP scale。"""
    device = torch.device("cuda")
    TRAIN.update(ARCH_TRAIN[arch])
    vocab = load_vocab(VOCAB_PATH)
    loader = _apply_loader("train", load_cmvn(CMVN_PATH), load_noise_bank(), train=True)
    model = CTCNet(AUDIO["n_mels"], len(vocab), MODEL_VARIANTS[arch]).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr)
    cast = torch.bfloat16 if dtype == "bfloat16" else torch.float16
    scaler = torch.cuda.amp.GradScaler(enabled=dtype != "bfloat16")
    criterion = torch.nn.CTCLoss(blank=0, zero_infinity=True)
    for step, (mel, lengths, labels, target_lengths) in enumerate(loader):
        if step >= steps:
            break
        mel, labels, target_lengths = mel.to(device), labels.to(device), target_lengths.to(device)
        with torch.cuda.amp.autocast(dtype=cast):
            logits = model(mel)
        log_probs = logits.log_softmax(dim=-1).float().transpose(0, 1)
        loss = criterion(log_probs, labels, model.logits_lengths(lengths), target_lengths)
        optimizer.zero_grad(set_to_none=True)
        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
        scaler.step(optimizer)
        scaler.update()
        if step % 20 == 0:
            print("%s step=%d loss=%.3f gnorm=%.2f scale=%.0f"
                  % (arch, step, float(loss), float(norm), scaler.get_scale()), flush=True)


if __name__ == "__main__":
    run(sys.argv[1] if len(sys.argv) > 1 else "large",
        dtype=sys.argv[2] if len(sys.argv) > 2 else "float16")
