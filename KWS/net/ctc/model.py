"""流式 CTC 声学模型：Log-Mel -> 卷积下采样 -> 单向前向 GRU -> 声韵母后验。

同时提供逐块(streaming)推理接口，供盒端 C 实现对齐参考。
"""
import torch
import torch.nn as nn

from KWS.net.ctc.rnnt import RNNTHead
from KWS.task.alarm_kws.config import MODEL


def _make_conv_block(in_channels, out_channels, stride):
    """卷积 + BN + ReLU，stride=(freq, time)。"""
    return nn.Sequential(
        nn.Conv2d(in_channels, out_channels, kernel_size=3, stride=stride, padding=1),
        nn.BatchNorm2d(out_channels),
        nn.ReLU(inplace=True),
    )


@torch.cuda.amp.custom_fwd(cast_inputs=torch.float32)
def _apply_gru(gru, hidden, state=None):
    """逐帧 GRU 前向强制 fp32：宽 GRU 在 fp16 下长程依赖会退化。"""
    return gru(hidden, state)


class CTCNet(nn.Module):
    """声韵母 CTC 模型，输出帧率 = 输入帧率 / time_stride。

    config 用于切换模型规模(small 703K / large 4.8M)，默认取 config.MODEL。
    """

    def __init__(self, n_mels, n_units, config=None):
        super().__init__()
        settings = MODEL if config is None else config
        channels = settings["conv_channels"]
        self.conv1 = _make_conv_block(1, channels, (1, 1))
        self.conv2 = _make_conv_block(channels, channels, (1, 2))
        self.conv3 = _make_conv_block(channels, channels, (1, 2))
        self.time_stride = settings["time_stride"]
        self.conv4 = _make_conv_block(channels, channels, (self.time_stride, 1))
        gru_input = channels * (n_mels // 4)
        self.gru = nn.GRU(
            input_size=gru_input,
            hidden_size=settings["gru_hidden"],
            num_layers=settings["gru_layers"],
            batch_first=True,
            dropout=settings["dropout"],
        )
        self.dropout = nn.Dropout(settings["dropout"])
        self.fc = nn.Linear(settings["gru_hidden"], n_units)
        # CDC 对照实验：卷积层后的辅助 CTC 头(ICTC)，仅 arch=small_cdc 时存在
        self.aux_fc = nn.Linear(gru_input, n_units) if settings.get("aux") else None
        # MFS 对照实验：Transducer 分支(预测网络+联合网络)，仅 arch=small_rnnt 时存在
        self.rnnt = RNNTHead(n_units, settings["gru_hidden"]) if settings.get("rnnt") else None

    def _conv(self, mel):
        """Log-Mel -> 卷积特征 [B, T/stride, C*F']。"""
        hidden = mel.unsqueeze(1)
        hidden = self.conv1(hidden)
        hidden = self.conv2(hidden)
        hidden = self.conv3(hidden)
        hidden = self.conv4(hidden)
        return hidden.permute(0, 2, 1, 3).flatten(2)

    def forward(self, mel, mel_lengths=None, with_aux=False, with_hidden=False):
        """mel: [B, T, F] -> logits: [B, T/stride, U]。

        with_aux 额外返回辅助头(CDC)；with_hidden 额外返回 GRU 输出(Transducer 分支输入)。
        """
        features = self._conv(mel)
        aux_logits = None
        if with_aux and self.aux_fc is not None:
            aux_logits = self.aux_fc(self.dropout(features))
        hidden, _ = _apply_gru(self.gru, features)
        logits = self.fc(self.dropout(hidden))
        outputs = [logits]
        if with_aux:
            outputs.append(aux_logits)
        if with_hidden:
            outputs.append(hidden)
        return outputs[0] if len(outputs) == 1 else tuple(outputs)

    def logits_lengths(self, mel_lengths):
        """输入帧数 -> 输出帧数(time_stride 下采样，padding=1)。"""
        return (mel_lengths - 1) // self.time_stride + 1


class StreamingCTC:
    """分块流式推理：累积音频后按 2 秒块前向，跨块携带 GRU 隐状态。

    块边界处的卷积上下文由 padding 近似(误差 <2 帧)；盒端 C 实现可缓存
    卷积尾帧做精确对齐，接口保持 process_chunk/reset 不变。
    """

    def __init__(self, model, chunk_frames=200):
        self.model = model
        self.chunk_frames = chunk_frames
        self.reset()

    def reset(self):
        self.hidden = None
        self.pending = []

    def process_chunk(self, mel_frames):
        """mel_frames: [n, F]，缓冲满一块才前向，返回新增帧 logits 或 None。"""
        self.pending.append(mel_frames)
        if sum(frames.shape[0] for frames in self.pending) < self.chunk_frames:
            return None
        buffer = torch.cat(self.pending, dim=0)
        self.pending = []
        return self._run(buffer)

    def flush(self):
        """把剩余未满一块的帧也前向一次(音频结束时调用)。"""
        if not self.pending:
            return None
        buffer = torch.cat(self.pending, dim=0)
        self.pending = []
        if buffer.shape[0] < 4:
            return None
        return self._run(buffer)

    def _run(self, buffer):
        """对缓冲帧做一次完整前向并推进 GRU 隐状态。"""
        with torch.no_grad():
            features = buffer.unsqueeze(0).unsqueeze(1)
            features = self.model.conv1(features)
            features = self.model.conv2(features)
            features = self.model.conv3(features)
            features = self.model.conv4(features)
            features = features.permute(0, 2, 1, 3).flatten(2)
            hidden, self.hidden = _apply_gru(self.model.gru, features, self.hidden)
            logits = self.model.fc(self.model.dropout(hidden))
        return logits.squeeze(0)
