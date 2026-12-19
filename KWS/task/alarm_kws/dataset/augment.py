"""波形级数据增强：语速扰动、加噪、混响、电话信道、增益。

噪声/混响以内存缓存的小片段库方式提供，避免每个样本都读取超长音频文件。
"""
import random

import soundfile as sf
import torch
import torchaudio

from KWS.task.alarm_kws.config import AUGMENT


def resample(wav, orig_sr, target_sr):
    """重采样到目标采样率，输入 [1, T]。"""
    if orig_sr == target_sr or wav.numel() == 0:
        return wav
    return torchaudio.functional.resample(wav, orig_sr, target_sr)


class AudioBank:
    """内存音频片段库：启动时随机截取若干短片段常驻内存。"""

    def __init__(self, paths, sample_rate, clip_seconds=5.0, max_clips=200):
        self.clips = []
        candidates = list(paths)
        random.shuffle(candidates)
        for path in candidates[:max_clips]:
            clip = self._load_clip(path, sample_rate, clip_seconds)
            if clip is not None and clip.shape[-1] > sample_rate // 4:
                self.clips.append(clip)
        print("[bank] 载入 %d/%d 个片段" % (len(self.clips), min(len(candidates), max_clips)))

    def _load_clip(self, path, sample_rate, clip_seconds):
        """从文件中随机起点截取一段并重采样。"""
        try:
            info = sf.info(path)
            total = info.frames
            want = int(clip_seconds * info.samplerate)
            if total <= want:
                data, orig_sr = sf.read(path, dtype="float32", always_2d=True)
            else:
                start = random.randint(0, total - want - 1)
                data, orig_sr = sf.read(
                    path, start=start, frames=want, dtype="float32", always_2d=True
                )
        except Exception:
            return None
        wav = torch.from_numpy(data).mean(dim=1, keepdim=True).t()
        return resample(wav, orig_sr, sample_rate)

    def __len__(self):
        return len(self.clips)

    def random_clip(self):
        """随机取一个已缓存片段。"""
        return self.clips[random.randrange(len(self.clips))]


def speed_perturb(wav, sr):
    """通过重采样模拟语速变化，同时改变时长与音高。"""
    rate = random.choice(AUGMENT["speed_rates"])
    if rate == 1.0:
        return wav
    new_sr = int(round(sr * rate))
    return resample(wav, new_sr, sr)


def telephone_channel(wav, sr):
    """8k 窄带往返，模拟电话/低采样率上行。"""
    if random.random() >= AUGMENT["telephone_prob"]:
        return wav
    down = resample(wav, sr, 8000)
    return resample(down, 8000, sr)


def add_noise(wav, noise, snr_db):
    """按目标 SNR 叠加噪声，噪声长度不足则循环。"""
    if noise.numel() == 0:
        return wav
    repeat = int(wav.shape[-1] / noise.shape[-1]) + 1
    noise = noise.repeat(1, repeat)[..., : wav.shape[-1]]
    signal_power = wav.pow(2).mean() + 1e-8
    noise_power = noise.pow(2).mean() + 1e-8
    scale = torch.sqrt(signal_power / (noise_power * (10 ** (snr_db / 10.0))))
    mixed = wav + noise * scale
    return torch.clamp(mixed, -1.0, 1.0)


def apply_rir(wav, rir):
    """与房间冲激响应卷积，模拟远场混响。"""
    if rir.numel() < 16:
        return wav
    rir = rir / (rir.abs().sum() + 1e-8)
    reverb = torchaudio.functional.fftconvolve(wav, rir)
    return reverb[..., : wav.shape[-1]]


def random_gain(wav):
    """随机电平调整。"""
    low, high = AUGMENT["gain_db_range"]
    gain = 10 ** (random.uniform(low, high) / 20.0)
    return torch.clamp(wav * gain, -1.0, 1.0)


def augment_waveform(wav, sr, noise_bank=None, rir_bank=None, strong=False):
    """完整增强链：语速 -> 混响 -> 加噪 -> 信道 -> 增益。"""
    wav = speed_perturb(wav, sr)
    if rir_bank is not None and len(rir_bank) and random.random() < AUGMENT["reverb_prob"]:
        wav = apply_rir(wav, rir_bank.random_clip())
    if noise_bank is not None and len(noise_bank):
        snr_db = random.uniform(*AUGMENT["snr_db_range"])
        if strong:
            snr_db = random.uniform(-5.0, 10.0)
        wav = add_noise(wav, noise_bank.random_clip(), snr_db)
    wav = telephone_channel(wav, sr)
    return random_gain(wav)


def load_audio(path, target_sr):
    """读取音频并统一为单声道、目标采样率，返回 [1, T] 与原始采样率。"""
    wav, orig_sr = torchaudio.load(path)
    if wav.shape[0] > 1:
        wav = wav.mean(dim=0, keepdim=True)
    if orig_sr != target_sr:
        wav = resample(wav, orig_sr, target_sr)
    return wav, target_sr
