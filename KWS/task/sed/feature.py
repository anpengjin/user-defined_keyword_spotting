"""帧化与逐帧声学特征：16 kHz 单声道，win 400 / hop 160 / n_fft 512。

每帧输出与玻璃破碎相关的整条证据链（detector.py 只做窗口统计与规则判决）：
    band_energy  分带能量，band_edges 默认 0/300/1k/2k/4k/8k/16k
    high_ratio   4k~16k 能量 / 全带能量（玻璃碎裂高频强）
    mid_ratio    2k~8k 能量 / 全带能量
    low_ratio    0~1k 能量 / 全带能量（关门、敲击等低频冲击的否决证据）
    flatness     1.5k~8k 功率谱 几何均值/算术均值（宽带噪声性，专利常用判据）
    flux         归一化正向谱通量（瞬态）
    centroid     谱质心 Hz
    zcr          过零率
    env_db       帧能量 dB（滑动平滑），rise_db 是其 5 帧差分（起振陡峭度）
"""
import numpy as np

EPS = 1e-10


def _apply_normalize(audio, peak):
    """按峰值归一化，使绝对能量门限与录音增益无关。"""
    signal = np.asarray(audio, dtype=np.float32).reshape(-1)
    scale = float(np.abs(signal).max())
    if scale <= EPS:
        return signal
    return (signal * (float(peak) / scale)).astype(np.float32)


def _apply_frames(audio, win_length, hop_length):
    """按 hop 切帧并乘汉明窗，返回 [T, win_length]；尾部不足一帧丢弃。"""
    if audio.size < win_length:
        audio = np.pad(audio, (0, win_length - audio.size))
    count = 1 + (audio.size - win_length) // hop_length
    offset = np.arange(win_length)[None, :] + hop_length * np.arange(count)[:, None]
    window = np.hamming(win_length).astype(np.float32)
    return audio[offset] * window


def _apply_power(frames, n_fft):
    """加窗帧 -> 单边功率谱 [T, n_fft//2+1]。"""
    spectrum = np.fft.rfft(frames, n=n_fft, axis=1)
    return (np.abs(spectrum) ** 2).astype(np.float32)


def _apply_band_energy(power, freqs, edges):
    """按 edges 累加分带能量，返回 [T, len(edges)-1]（带宽越界的分带为空，能量为 0）。"""
    bands = []
    for index in range(len(edges) - 1):
        low, high = float(edges[index]), float(edges[index + 1])
        mask = (freqs >= low) & (freqs < high)
        bands.append(power[:, mask].sum(axis=1))
    return np.stack(bands, axis=1)


def _apply_ratio(bands, edges, low, high):
    """[low, high) 覆盖的分带能量之和 / 全带能量，得到能量占比。"""
    total = np.maximum(bands.sum(axis=1), EPS)
    mask = np.array(
        [(float(edges[i]) >= low) and (float(edges[i]) < high) for i in range(bands.shape[1])]
    )
    if not mask.any():
        return np.zeros(bands.shape[0], dtype=np.float32)
    return (bands[:, mask].sum(axis=1) / total).astype(np.float32)


def _apply_flatness(power, freqs, band):
    """目标频带内逐帧谱平坦度 = 几何均值 / 算术均值（宽带噪声趋近 1，线谱趋近 0）。"""
    mask = (freqs >= float(band[0])) & (freqs <= float(band[1]))
    sub = np.maximum(power[:, mask], EPS)
    geometric = np.exp(np.mean(np.log(sub), axis=1))
    return geometric / np.maximum(np.mean(sub, axis=1), EPS)


def _apply_flux(power):
    """归一化正向谱通量：功率谱除以自身总和后，取相邻帧增量的正部之和。"""
    norm = power / np.maximum(power.sum(axis=1, keepdims=True), EPS)
    delta = np.diff(norm, axis=0, prepend=norm[:1])
    return np.maximum(delta, 0.0).sum(axis=1)


def _apply_centroid(power, freqs):
    """谱质心 Hz。"""
    total = np.maximum(power.sum(axis=1), EPS)
    return (power * freqs[None, :]).sum(axis=1) / total


def _apply_zcr(frames):
    """逐帧过零率 = 符号变化次数 / 窗长。"""
    signs = np.signbit(frames)
    changes = np.count_nonzero(signs[:, 1:] != signs[:, :-1], axis=1)
    return changes / float(frames.shape[1])


def _apply_smooth(values, width):
    """滑动平均（边界用最近值填充），宽度 <= 1 时原样返回。"""
    width = max(1, int(width))
    if width <= 1 or values.size <= 1:
        return np.asarray(values, dtype=np.float64)
    half = width // 2
    padded = np.pad(values, (half, width - 1 - half), mode="edge")
    kernel = np.ones(width) / float(width)
    return np.convolve(padded, kernel, mode="valid")


def _apply_envelope(power, smooth_frames, lag):
    """帧能量 dB、平滑包络 env_db 与 lag 帧差分 rise_db。"""
    energy_db = 10.0 * np.log10(np.maximum(power.sum(axis=1), EPS))
    env_db = _apply_smooth(energy_db, smooth_frames)
    rise_db = np.zeros_like(env_db)
    if lag > 0 and env_db.size > lag:
        rise_db[lag:] = env_db[lag:] - env_db[:-lag]
    return env_db, rise_db


def extract_features(audio, config):
    """把 16 kHz 单声道波形转成逐帧特征字典列表（帧数 = 1 + (N-win)//hop）。"""
    audio_cfg = config.get("audio") or {}
    feat_cfg = config.get("feature") or {}
    sr = int(audio_cfg.get("sample_rate", 16000))
    win = int(audio_cfg.get("win_length", 400))
    hop = int(audio_cfg.get("hop_length", 160))
    n_fft = int(audio_cfg.get("n_fft", 512))
    edges = audio_cfg.get("band_edges") or [0, 300, 1000, 2000, 4000, 8000, 16000]
    flat_band = feat_cfg.get("flatness_band") or [1500, 8000]

    signal = _apply_normalize(audio, audio_cfg.get("peak", 0.95))
    frames = _apply_frames(signal, win, hop)
    power = _apply_power(frames, n_fft)
    freqs = np.fft.rfftfreq(n_fft, 1.0 / sr)
    bands = _apply_band_energy(power, freqs, edges)
    high_ratio = _apply_ratio(bands, edges, 4000.0, 16000.0)
    mid_ratio = _apply_ratio(bands, edges, 2000.0, 8000.0)
    low_ratio = _apply_ratio(bands, edges, 0.0, 1000.0)
    flatness = _apply_flatness(power, freqs, flat_band)
    flux = _apply_flux(power)
    centroid = _apply_centroid(power, freqs)
    zcr = _apply_zcr(frames)
    env_db, rise_db = _apply_envelope(
        power, feat_cfg.get("env_smooth_frames", 3), feat_cfg.get("rise_lag_frames", 5)
    )
    return [
        {
            "index": index,
            "band_energy": bands[index].astype(np.float32),
            "high_ratio": float(high_ratio[index]),
            "mid_ratio": float(mid_ratio[index]),
            "low_ratio": float(low_ratio[index]),
            "flatness": float(flatness[index]),
            "flux": float(flux[index]),
            "centroid": float(centroid[index]),
            "zcr": float(zcr[index]),
            "env_db": float(env_db[index]),
            "rise_db": float(rise_db[index]),
        }
        for index in range(bands.shape[0])
    ]
