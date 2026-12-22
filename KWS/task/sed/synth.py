"""合成玻璃破碎声与负样本，用于无外部数据时的自检与阈值调参。

正样本：短促冲击（attack <= 5 ms）+ 宽带噪声（4k~16k 加重）+ 指数衰减
        （到 -40 dB 用时 0.3~1.2 s，即功率时间常数 0.065~0.26 s）+ 若干"碎片叮当"
        短脉冲 + 随机混响尾巴与轻度底噪。
负样本（8 类，每类 >= 10 条）：持续白噪、持续粉噪、关门低频冲击、谐波语音式信号、
        单音/双音提示音、音乐式多正弦和弦、金属餐具碰撞（最易混淆的硬负样本）、
        鼓掌/拍击（宽带短脉冲）。

所有随机参数由 synth.seed 驱动，固定种子可复现；输出统一 16 kHz float32 单声道。
"""
import numpy as np

SR = 16000


def _apply_normalize(wave, peak):
    """按峰值归一化。"""
    scale = float(np.abs(wave).max())
    if scale <= 1e-9:
        return np.zeros_like(wave, dtype=np.float32)
    return (wave * (float(peak) / scale)).astype(np.float32)


def _apply_spectrum_noise(rng, size, gain):
    """白噪声经频域增益整形后做时域归一，返回 [size]。"""
    spectrum = np.fft.rfft(rng.standard_normal(size))
    freqs = np.fft.rfftfreq(size, 1.0 / SR)
    wave = np.fft.irfft(spectrum * gain(freqs), n=size)
    return wave / max(float(np.abs(wave).max()), 1e-9)


def _apply_high_band(rng, size):
    """宽带噪声并在 4 kHz 以上加 9 dB，模拟玻璃碎裂的高频"沙沙"成分。"""
    gain = lambda freqs: np.where(freqs >= 4000.0, 10 ** (9.0 / 20.0), 1.0)
    return _apply_spectrum_noise(rng, size, gain)


def _apply_pink(rng, size):
    """1/f 粉噪：频域幅度按 1/sqrt(f) 衰减。"""
    gain = lambda freqs: 1.0 / np.sqrt(np.maximum(freqs, 1.0))
    return _apply_spectrum_noise(rng, size, gain)


def _apply_lowpass(rng, size, cutoff):
    """低通噪声（模拟门体/墙体的低频冲击）。"""
    gain = lambda freqs: 1.0 / (1.0 + (freqs / cutoff) ** 4)
    return _apply_spectrum_noise(rng, size, gain)


def _apply_burst(rng, size, onset):
    """正样本主体：<=5 ms 冲击 + 高频宽带噪声 + 指数衰减。"""
    tau = rng.uniform(0.065, 0.26)
    attack = rng.uniform(0.0005, 0.005)
    elapsed = np.arange(size) / SR - onset
    envelope = np.where(elapsed >= 0.0, np.exp(-np.maximum(elapsed, 0.0) / tau), 0.0)
    envelope *= np.clip(elapsed / max(attack, 1e-6), 0.0, 1.0)
    return _apply_high_band(rng, size) * envelope


def _apply_clatter(rng, size, onset):
    """碎片叮当：2~5 个 3~7 kHz 阻尼正弦短脉冲，落在主冲击后 0.10~0.50 s。"""
    time = np.arange(size) / SR
    wave = np.zeros(size)
    for _ in range(int(rng.integers(2, 6))):
        elapsed = time - (onset + rng.uniform(0.10, 0.50))
        ring = np.where(
            elapsed >= 0.0,
            np.sin(2.0 * np.pi * rng.uniform(3000.0, 7000.0) * np.maximum(elapsed, 0.0))
            * np.exp(-np.maximum(elapsed, 0.0) / rng.uniform(0.010, 0.050)),
            0.0,
        )
        wave += rng.uniform(0.06, 0.18) * ring
    return wave


def _apply_reverb(rng, wave, cfg):
    """叠加一段 0.15~0.35 s 的指数衰减噪声混响尾巴（直达声保持不变）。"""
    size = wave.size
    length = int(rng.uniform(0.15, 0.35) * SR)
    impulse = np.zeros(length)
    impulse[0] = 1.0
    impulse[1:] = rng.standard_normal(length - 1) * 0.25 * np.exp(
        -np.arange(1, length) / (0.30 * length)
    )
    return np.convolve(wave, impulse)[:size]


def synth_positive(rng, cfg, index=0):
    """合成一条玻璃破碎正样本，返回 (波形, 真实起点 ms)。"""
    size = int(round(float(cfg.get("duration_s", 2.5)) * SR))
    onset = rng.uniform(*cfg.get("onset_range_s", [0.3, 0.7]))
    wave = _apply_burst(rng, size, onset) + _apply_clatter(rng, size, onset)
    if rng.random() < float(cfg.get("reverb_prob", 0.6)):
        wave = _apply_reverb(rng, wave, cfg)
    floor = 10 ** (float(cfg.get("noise_floor_db", -50.0)) / 20.0)
    wave = wave + floor * rng.standard_normal(size)
    return _apply_normalize(wave, float(cfg.get("peak", 0.95))), onset * 1000.0


def _apply_gate(wave, start, ramp):
    """在 start 处用 ramp 秒线性开闸，其余保持原样（制造"突然出现"的持续段）。"""
    index = np.arange(wave.size)
    return wave * np.clip((index - start) / max(ramp * SR, 1.0), 0.0, 1.0)


def _neg_noise(rng, cfg, pink):
    """持续白噪/粉噪；一半做成突然开闸后持续，用于压测"持续噪声"否决。"""
    size = int(round(float(cfg.get("duration_s", 2.5)) * SR))
    wave = _apply_pink(rng, size) if pink else rng.standard_normal(size)
    if rng.random() < 0.5:
        wave = _apply_gate(wave, int(rng.uniform(0.3, 0.7) * SR), 0.005)
    return _apply_normalize(wave, float(cfg.get("peak", 0.95)))


def _neg_door(rng, cfg):
    """关门低频冲击：40~120 Hz 阻尼振荡 + 低通噪声，高频占比低。"""
    size = int(round(float(cfg.get("duration_s", 2.5)) * SR))
    onset = rng.uniform(0.3, 0.7)
    elapsed = np.arange(size) / SR - onset
    tau = rng.uniform(0.05, 0.12)
    envelope = np.where(elapsed >= 0.0, np.exp(-np.maximum(elapsed, 0.0) / tau), 0.0)
    envelope *= np.clip(elapsed / 0.002, 0.0, 1.0)
    body = np.sin(2.0 * np.pi * rng.uniform(40.0, 120.0) * np.maximum(elapsed, 0.0))
    thump = _apply_lowpass(rng, size, rng.uniform(300.0, 800.0))
    wave = (0.9 * body + 0.4 * thump) * envelope
    return _apply_normalize(wave, float(cfg.get("peak", 0.95)))


def _neg_speech(rng, cfg):
    """谐波语音式信号：基频 100~220 Hz + 三个共振峰加权 + 音节包络。"""
    size = int(round(float(cfg.get("duration_s", 2.5)) * SR))
    time = np.arange(size) / SR
    f0 = rng.uniform(100.0, 220.0)
    formants = [rng.uniform(400.0, 900.0), rng.uniform(1000.0, 2000.0), rng.uniform(2200.0, 3200.0)]
    wave = np.zeros(size)
    for harmonic in range(1, 80):
        if harmonic * f0 > 7800.0:
            break
        weight = sum(np.exp(-0.5 * ((harmonic * f0 - formant) / 220.0) ** 2) for formant in formants)
        wave += (0.02 + weight) / harmonic * np.sin(
            2.0 * np.pi * harmonic * f0 * time + rng.uniform(0.0, 2.0 * np.pi)
        )
    envelope = np.zeros(size)
    for start in np.arange(rng.uniform(0.2, 0.4), time[-1] - 0.1, rng.uniform(0.22, 0.42)):
        elapsed = time - start
        length = min(size, int((start + rng.uniform(0.12, 0.28)) * SR))
        segment = np.clip(elapsed / 0.025, 0.0, 1.0) * np.clip((time - time[length - 1]) / -0.03, 0.0, 1.0)
        envelope = np.maximum(envelope, segment)
    return _apply_normalize(wave * envelope, float(cfg.get("peak", 0.95)))


def _neg_beep(rng, cfg):
    """单音/双音提示音：0.8~3 kHz 正弦，20 ms 起落，重复 2~3 次。"""
    size = int(round(float(cfg.get("duration_s", 2.5)) * SR))
    time = np.arange(size) / SR
    wave = np.zeros(size)
    tones = [rng.uniform(800.0, 3000.0)] + ([rng.uniform(800.0, 3000.0)] if rng.random() < 0.5 else [])
    for start in np.arange(rng.uniform(0.2, 0.4), time[-1] - 0.2, 0.55):
        for tone in tones:
            elapsed = time - start
            envelope = np.clip(elapsed / 0.02, 0.0, 1.0) * np.clip((0.25 - elapsed) / 0.02, 0.0, 1.0)
            wave += np.sin(2.0 * np.pi * tone * np.maximum(elapsed, 0.0)) * envelope
    return _apply_normalize(wave, float(cfg.get("peak", 0.95)))


def _neg_chord(rng, cfg):
    """音乐式多正弦和弦：3~4 个基音各带 2~3 次谐波，慢起振。"""
    size = int(round(float(cfg.get("duration_s", 2.5)) * SR))
    time = np.arange(size) / SR
    wave = np.zeros(size)
    for _ in range(int(rng.integers(3, 5))):
        base = rng.uniform(180.0, 700.0)
        for harmonic in range(1, 4):
            if base * harmonic > 7800.0:
                break
            wave += (0.6 ** (harmonic - 1)) * np.sin(
                2.0 * np.pi * base * harmonic * time + rng.uniform(0.0, 2.0 * np.pi)
            )
    envelope = np.clip(time / 0.08, 0.0, 1.0) * np.clip((time[-1] - time) / 0.4, 0.0, 1.0)
    return _apply_normalize(wave * envelope, float(cfg.get("peak", 0.95)))


def _neg_metal(rng, cfg):
    """金属餐具碰撞（最易混淆）：2.5~9 kHz 非谐分音 + 30~150 ms 快速衰减。"""
    size = int(round(float(cfg.get("duration_s", 2.5)) * SR))
    onset = rng.uniform(0.3, 0.7)
    elapsed = np.arange(size) / SR - onset
    tau = rng.uniform(0.03, 0.15)
    envelope = np.where(elapsed >= 0.0, np.exp(-np.maximum(elapsed, 0.0) / tau), 0.0)
    envelope *= np.clip(elapsed / 0.001, 0.0, 1.0)
    wave = np.zeros(size)
    for _ in range(int(rng.integers(4, 9))):
        partial = rng.uniform(2500.0, 9000.0)
        wave += rng.uniform(0.3, 1.0) * np.sin(
            2.0 * np.pi * partial * np.maximum(elapsed, 0.0) + rng.uniform(0.0, 6.28)
        )
    wave = wave * envelope + 0.25 * envelope * _apply_lowpass(rng, size, 6000.0)
    return _apply_normalize(wave, float(cfg.get("peak", 0.95)))


def _neg_clap(rng, cfg):
    """鼓掌/拍击：1~3 次宽带短脉冲，20~80 ms 衰减，高频占比高但持续时间极短。"""
    size = int(round(float(cfg.get("duration_s", 2.5)) * SR))
    wave = np.zeros(size)
    for _ in range(int(rng.integers(1, 4))):
        onset = rng.uniform(0.3, 1.4)
        elapsed = np.arange(size) / SR - onset
        tau = rng.uniform(0.02, 0.08)
        envelope = np.where(elapsed >= 0.0, np.exp(-np.maximum(elapsed, 0.0) / tau), 0.0)
        envelope *= np.clip(elapsed / 0.0015, 0.0, 1.0)
        wave += envelope * _apply_high_band(rng, size)
    return _apply_normalize(wave, float(cfg.get("peak", 0.95)))


def synth_negative(rng, cfg, kind):
    """按类别合成一条负样本。"""
    builders = {
        "white": lambda: _neg_noise(rng, cfg, pink=False),
        "pink": lambda: _neg_noise(rng, cfg, pink=True),
        "door": lambda: _neg_door(rng, cfg),
        "speech": lambda: _neg_speech(rng, cfg),
        "beep": lambda: _neg_beep(rng, cfg),
        "chord": lambda: _neg_chord(rng, cfg),
        "metal": lambda: _neg_metal(rng, cfg),
        "clap": lambda: _neg_clap(rng, cfg),
    }
    return builders[kind]()


def build_cases(cfg):
    """按固定种子生成自检集：正样本 n_pos 条 + 8 类负样本各 n_neg_per_kind 条。"""
    cfg = cfg or {}
    seed = int(cfg.get("seed", 20261221))
    cases = []
    for index in range(int(cfg.get("n_pos", 40))):
        rng = np.random.default_rng(seed + 1000 + index)
        wave, onset_ms = synth_positive(rng, cfg, index)
        cases.append({
            "name": "pos_%03d" % index, "kind": "glass_break",
            "label": 1, "wave": wave, "onset_ms": onset_ms,
        })
    kinds = ["white", "pink", "door", "speech", "beep", "chord", "metal", "clap"]
    for kind_index, kind in enumerate(kinds):
        for index in range(int(cfg.get("n_neg_per_kind", 10))):
            rng = np.random.default_rng(seed + 2000 + 100 * kind_index + index)
            cases.append({
                "name": "neg_%s_%02d" % (kind, index), "kind": kind,
                "label": 0, "wave": synth_negative(rng, cfg, kind), "onset_ms": 0.0,
            })
    return cases
