"""Transducer(RNN-T)分支：预测网络 + 联合网络，供 MFS(CTC+RNN-T)融合实验使用。

论文: TDT-KWS(arXiv:2403.13332) / MFA-KWS(arXiv:2412.12635)
参考实现: https://github.com/x-lance/kwstreamingsearch (Apache-2.0)

与论文一致的约定:
  预测网络输入 = [blank, u1, ..., uU] (U = 关键词单元数)，联合网络对每个
  (帧, 状态) 对输出词表后验，形状 [T, U+1, V]，供 RNNTStreamingSearch 解码。
"""
import torch
import torch.nn as nn


class RNNTHead(nn.Module):
    """预测网络(Embedding+GRU) + 联合网络(加和+tanh+线性)，参数量约 75 K。"""

    def __init__(self, vocab_size, enc_hidden, pred_hidden=64, joint_hidden=128, blank_id=0):
        super().__init__()
        self.blank_id = blank_id
        self.embed = nn.Embedding(vocab_size, pred_hidden)
        self.predictor = nn.GRU(pred_hidden, pred_hidden, num_layers=1, batch_first=True)
        self.enc_proj = nn.Linear(enc_hidden, joint_hidden)
        self.pred_proj = nn.Linear(pred_hidden, joint_hidden)
        self.out = nn.Linear(joint_hidden, vocab_size)

    def predict(self, targets):
        """targets [B, U] -> 预测状态 [B, U+1, pred_hidden]，第 0 帧为 blank 起始符。"""
        sos = torch.full(
            (targets.shape[0], 1), self.blank_id, dtype=targets.dtype, device=targets.device
        )
        inputs = torch.cat([sos, targets], dim=1)
        hidden, _ = self.predictor(torch.tanh(self.embed(inputs)))
        return hidden

    def joint_logits(self, enc, targets, chunk=256):
        """enc [B, T, He] + targets [B, U] -> logits [B, T, U+1, V]，按帧分块省显存。"""
        pred_term = self.pred_proj(self.predict(targets))  # [B, U+1, J]
        enc_term = self.enc_proj(enc)  # [B, T, J]
        pieces = []
        for start in range(0, enc_term.shape[1], chunk):
            window = enc_term[:, start : start + chunk].unsqueeze(2) + pred_term.unsqueeze(1)
            pieces.append(self.out(torch.tanh(window)))
        return torch.cat(pieces, dim=1)

    def keyword_logits(self, enc, targets, chunk=256):
        """enc [T, He] + 多关键词 targets [K, U] -> logits [K, T, U+1, V]。

        评估时一条音频要对 18 个关键词打分，共享编码结果，一次算完所有关键词。
        """
        pred_term = self.pred_proj(self.predict(targets)).unsqueeze(1)  # [K, 1, U+1, J]
        enc_term = self.enc_proj(enc).unsqueeze(0)  # [1, T, J]
        pieces = []
        for start in range(0, enc_term.shape[1], chunk):
            window = enc_term[:, start : start + chunk].unsqueeze(2) + pred_term
            pieces.append(self.out(torch.tanh(window)))
        return torch.cat(pieces, dim=1)
