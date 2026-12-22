"""规则打分 + 因果状态机判决：玻璃破碎声检测（不含任何训练模型/神经网络）。

证据链（与专利/应用笔记的做法一致）：
    1) 候选起点：起振陡（rise_db > rise_th）、瞬态强（flux > flux_th）、高频占比高
       （high_ratio > high_ratio_th）三条同时满足；
    2) 起点后开 600 ms 窗口（window_ms 可配），统计 flatness_max / high_ratio_mean /
       centroid_mean / zcr_mean / 峰后 10 dB 衰减用时 decay_ms / 有效能量持续
       duration_ms；
    3) 每项证据按 YAML 断点分段线性映射到 0~1，加权求和得 score；同时要求命中的
       判据数 >= min_hits，且 score >= score_th 才判为玻璃破碎；
    4) 显式否决（不靠分数兜底）：低频主导 -> 关门/敲击，峰后 10 dB 衰减在窗口内未发生
       或有效能量过长 -> 持续噪声（起振平缓的持续噪声在候选起点阶段就被 rise_th 挡掉），
       平坦度过低 -> 单音/语音；
    5) 不应期：命中后 1 s 内不再触发，同一次碎裂只报一个事件。

参考:
    TI SLA A351《A Simple Glass-Breakage Detector Using an MSP430 MCU》——
    频段能量占比 + 过零计数 + 峰值计数判据（频域组成比在 4~8 kHz 段判决）；
    https://www.ti.com/document-viewer/lit/html/SLAA351
    CN114429769B《玻璃破碎声音侦测方法及相关设备》—— 先判"爆裂音"，再要求峰后
    Np 帧能量衰减量落在预设范围（排除短爆音）；
    https://zhuanli.tianyancha.com/21d3090d156d4a4362e82c839fc8b6a3
    US4837558《Glass break detector》—— 4~8 kHz 响应峰 + 固定时间窗内的峰值计数；
    https://patents.justia.com/patent/4837558
    参考: US5450061 Glass break detection using temporal sequence of selected frequency
    characteristics — https://patentimages.storage.googleapis.com/pdfs/US5450061.pdf
    参考: US5742232 Glass breaking detection device — https://patentimages.storage.googleapis.com/pdfs/US5742232.pdf
    参考: EP3665484B1 Acceleration-based window glass break detection —
    https://data.epo.org/publication-server/rest/v1.0/publication-dates/20221005/patents/EP3665484NWB1/document.pdf
    参考: CN205209626U 基于特征音频识别的传感器 — https://www.xjishu.com/zhuanli/52/CN205209626.html
    参考: CN202111303058 一种基于频谱分析的车窗远程防盗报警系统及方法 —
    https://www.xjishu.com/zhuanli/29/202111303058.html
    参考: On application of Wavelet Packets Decomposition to glass breaks acoustic signal
    features extraction — https://www.imeko.info/publications/tc4-2008/IMEKO-TC4-2008-085.pdf
    参考: Reliable detection of audio events in highly noisy environments —
    https://www.cs.rug.nl/~nick/wp-content/uploads/2016/10/PRL-audio-bag-of-words.pdf
    参考: Sound Event Detection: A Tutorial — https://arxiv.org/abs/2107.05463
    参考: ESC: Dataset for Environmental Sound Classification —
    http://karol.piczak.com/papers/Piczak2015-ESC-Dataset.pdf
    dmunkvold/Glass-Break-Detection（开源实现调研，指向 MIVIA 玻璃破碎数据集）;
    https://github.com/dmunkvold/Glass-Break-Detection
    van598/glass-breaking-detection（开源实现：预加重 + mel 谱特征提取）;
    https://github.com/van598/glass-breaking-detection
"""
import numpy as np


class GlassBreakDetector:
    """因果状态机：逐帧吃特征，凑满窗口后按规则打分并输出事件。"""

    def __init__(self, config):
        cfg = config or {}
        audio_cfg = cfg.get("audio") or {}
        det = cfg.get("detector") or {}
        sr = float(audio_cfg.get("sample_rate", 16000))
        self.hop_ms = 1000.0 * float(audio_cfg.get("hop_length", 160)) / sr
        self.rise_th = float(det.get("rise_th", 8.0))
        self.flux_th = float(det.get("flux_th", 0.15))
        self.high_ratio_th = float(det.get("high_ratio_th", 0.25))
        self.min_env_db = float(det.get("min_env_db", -55.0))
        window = float(det.get("window_ms", 600)) / self.hop_ms
        self.window_frames = max(2, int(round(window)))
        hold = float(det.get("refractory_ms", 1000)) / self.hop_ms
        self.refractory_frames = max(0, int(round(hold)))
        self.decay_drop_db = float(det.get("decay_drop_db", 10.0))
        self.duration_drop_db = float(det.get("duration_drop_db", 15.0))
        # 窗口内始终没回落到 峰值-decay_drop_db 时用的哨兵值（远大于任何合法衰减用时）
        self.decay_missing_ms = 5000.0
        self.score_th = float(det.get("score_th", 0.60))
        self.min_hits = int(det.get("min_hits", 4))
        self.weights = {name: float(value) for name, value in (det.get("weights") or {}).items()}
        self.maps = {
            name: [(float(point[0]), float(point[1])) for point in points]
            for name, points in (det.get("maps") or {}).items()
        }
        self.hits = det.get("hits") or {}
        self.veto = det.get("veto") or {}
        self.reset()

    def reset(self):
        """清空状态机（换文件时调用）。"""
        self.state = "idle"
        self.hold = 0
        self.frame_index = 0
        self.onset_index = 0
        self.buffer = []
        self.last_judge = None  # 最近一次窗口判决的证据，供 runner 打印拒绝原因

    def process(self, frame):
        """推进一帧特征，返回本次新产生的事件列表（通常为空）。"""
        index = self.frame_index
        self.frame_index += 1
        if self.state == "refractory":
            self.hold -= 1
            if self.hold <= 0:
                self.state = "idle"
            return []
        if self.state == "idle":
            if self._apply_onset(frame):
                self.state, self.onset_index, self.buffer = "window", index, [frame]
            return []
        self.buffer.append(frame)
        if len(self.buffer) < self.window_frames:
            return []
        event = self._apply_judge()
        return [event] if event else []

    def process_sequence(self, frames):
        """整段特征依次过状态机，返回全部事件。"""
        events = []
        for frame in frames:
            events.extend(self.process(frame))
        return events

    def _apply_onset(self, frame):
        """候选起点：起振陡 + 瞬态强 + 高频占比高 + 不低于能量门限。"""
        if frame["rise_db"] < self.rise_th:
            return False
        if frame["flux"] < self.flux_th:
            return False
        if frame["high_ratio"] < self.high_ratio_th:
            return False
        return frame["env_db"] >= self.min_env_db

    def _apply_judge(self):
        """窗口凑满后：统计证据 -> 打分 -> 否决 -> 命中则出事件并进入不应期。"""
        evidence = self._apply_evidence()
        parts, score = self._apply_score(evidence)
        hits = self._apply_hits(evidence)
        veto = self._apply_veto(evidence)
        evidence.update({"score": score, "hits": hits, "parts": parts, "veto": veto})
        self.last_judge = evidence
        self.buffer = []
        if veto or score < self.score_th or hits < self.min_hits:
            self.state = "idle"
            return None
        self.state, self.hold = "refractory", self.refractory_frames
        return {
            "start_ms": self.onset_index * self.hop_ms,
            "end_ms": self.onset_index * self.hop_ms + evidence["duration_ms"],
            "decide_ms": self.frame_index * self.hop_ms,
            "score": score,
            "evidence": evidence,
        }

    def _apply_evidence(self):
        """起点后窗口的证据：平坦度峰值、高频/质心/过零率均值、衰减用时、持续时长。

        谱类证据只在"有效能量帧"（env >= 峰值-20 dB）上统计：静音/尾巴帧的功率
        只剩数值底噪，平坦度会虚高到 1，直接取全场最大值会把提示音误判成宽带噪声。
        """
        env = np.array([item["env_db"] for item in self.buffer], dtype=np.float64)
        peak_index = int(np.argmax(env))
        peak_db = float(env[peak_index])
        active = np.flatnonzero(env >= peak_db - self.duration_drop_db)
        self.active = [item for item, value in zip(self.buffer, env) if value >= peak_db - 20.0]
        return {
            "flatness_max": max(item["flatness"] for item in self.active),
            "high_ratio_mean": self._apply_mean("high_ratio"),
            "low_ratio_mean": self._apply_mean("low_ratio"),
            "centroid_mean": self._apply_mean("centroid"),
            "zcr_mean": self._apply_mean("zcr"),
            "flux_peak": max(item["flux"] for item in self.active),
            "decay_ms": self._apply_decay(env, peak_index, peak_db),
            "duration_ms": (float(active[-1]) + 1.0) * self.hop_ms if active.size else 0.0,
            "peak_db": peak_db,
        }

    def _apply_mean(self, key):
        """有效能量帧上某一特征的均值。"""
        return float(np.mean([item[key] for item in self.active]))

    def _apply_decay(self, env, peak_index, peak_db):
        """峰后能量回落到 峰值-decay_drop_db 的用时；窗口内没回落则返回哨兵值（未衰减）。"""
        below = np.flatnonzero(env[peak_index:] <= peak_db - self.decay_drop_db)
        if below.size == 0:
            return self.decay_missing_ms
        return float(below[0]) * self.hop_ms

    def _apply_score(self, evidence):
        """每项证据按 YAML 断点分段线性映射到 0~1，加权求和得总分。"""
        parts, total = {}, 0.0
        for name, weight in self.weights.items():
            points = self.maps.get(name) or [(0.0, 0.0)]
            value = float(evidence.get(name, 0.0))
            score = float(np.interp(value, [p[0] for p in points], [p[1] for p in points]))
            parts[name] = round(score, 4)
            total += weight * score
        return parts, round(total / max(sum(self.weights.values()), 1e-6), 4)

    def _apply_hits(self, evidence):
        """按 YAML 判据计数：标量为下限，二元列表为闭区间。"""
        count = 0
        for name, rule in self.hits.items():
            value = float(evidence.get(name, 0.0))
            if isinstance(rule, (list, tuple)) and len(rule) == 2:
                count += int(float(rule[0]) <= value <= float(rule[1]))
            else:
                count += int(value >= float(rule))
        return count

    def _apply_veto(self, evidence):
        """显式否决：低频主导、持续噪声、过快回落、单音/语音；返回中文拒绝原因或 None。"""
        low = self.veto.get("low_freq") or {}
        if (evidence["low_ratio_mean"] >= float(low.get("low_ratio_min", 0.55))
                and evidence["high_ratio_mean"] <= float(low.get("high_ratio_max", 0.30))):
            return str(low.get("label", "低频主导"))
        transient = self.veto.get("transient") or {}
        if evidence["decay_ms"] < float(transient.get("decay_ms_min", 0.0)):
            return str(transient.get("label", "过快回落"))
        sustained = self.veto.get("sustained") or {}
        if evidence["decay_ms"] > float(sustained.get("decay_ms_max", 1e9)):
            return str(sustained.get("label", "持续噪声"))
        if evidence["duration_ms"] > float(sustained.get("duration_ms_max", 1e9)):
            return str(sustained.get("label", "持续噪声"))
        tonal = self.veto.get("tonal") or {}
        if evidence["flatness_max"] < float(tonal.get("flatness_min", 0.13)):
            return str(tonal.get("label", "单音或语音"))
        return None
