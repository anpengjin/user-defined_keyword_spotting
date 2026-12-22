"""玻璃破碎声检测 runner：合成集自检 / 真实 wav 逐个检测。

参数全部来自 config/kws_glass_detect.yaml（audio / feature / detector / synth / eval）：
    eval.wav      给单文件路径 -> 只检测这一条
    eval.wav_dir  给目录      -> 递归检测目录下所有 wav
    两者都为空               -> 跑 synth.py 的合成集自检，打印逐条判定与
                                「正样本召回 / 负样本误报率 / 各类误报率 / 平均判决延迟」

用法（在 kws/ 下，已设 PYTHONPATH）：
    python -m KWS.train --task=sed --config=kws_glass_detect.yaml \
        --engine=engine.runner_glass_detect --mode=run
"""
import glob
import os

import numpy as np

from KWS.task.sed.config import load_config
from KWS.task.sed.detector import GlassBreakDetector
from KWS.task.sed.feature import extract_features
from KWS.task.sed.synth import build_cases

KIND_NAMES = {
    "glass_break": "玻璃破碎",
    "white": "白噪",
    "pink": "粉噪",
    "door": "关门",
    "speech": "语音",
    "beep": "提示音",
    "chord": "和弦",
}


class RunnerGlassDetect:
    """传统信号处理玻璃破碎检测：合成集自检、单文件与目录批量检测。"""

    def __init__(self, config):
        self.config = config or {}
        self.detector = GlassBreakDetector(self.config)
        audio_cfg = self.config.get("audio") or {}
        det_cfg = self.config.get("detector") or {}
        self.sample_rate = int(audio_cfg.get("sample_rate", 16000))
        self.window_ms = float(det_cfg.get("window_ms", 600))

    def _apply_detect(self, wave):
        """波形 -> (事件列表, 帧数)；先重置状态机，保证文件之间互不影响。"""
        frames = extract_features(wave, self.config)
        self.detector.reset()
        return self.detector.process_sequence(frames), len(frames)

    def _apply_wav(self, path):
        """读任意 wav 为单声道 16 kHz（torchaudio 读取 + 重采样）。"""
        import torchaudio

        wave, sr = torchaudio.load(path)
        wave = wave.mean(dim=0, keepdim=True)
        if int(sr) != self.sample_rate:
            wave = torchaudio.functional.resample(wave, int(sr), self.sample_rate)
        return wave.squeeze(0).numpy().astype(np.float32)

    def _apply_format(self, event):
        """把事件压成一行文本（含主要证据）。"""
        ev = event["evidence"]
        return ("[%4.0f~%4.0f ms] score=%.2f hits=%d flat=%.2f high=%.2f centroid=%.0fHz "
                "zcr=%.2f flux=%.2f decay=%.0fms dur=%.0fms"
                % (event["start_ms"], event["end_ms"], event["score"], ev["hits"],
                   ev["flatness_max"], ev["high_ratio_mean"], ev["centroid_mean"],
                   ev["zcr_mean"], ev["flux_peak"], ev["decay_ms"], ev["duration_ms"]))

    def _apply_line(self, case, events):
        """打印单条自检样本的判定结果与关键证据。"""
        decide = "玻璃破碎" if events else "非玻璃破碎"
        tag = "[正]" if case["label"] else "[负]"
        detail = self._apply_format(events[0]) if events else self._apply_reject()
        print("%s %-16s 判定=%-6s %s" % (tag, case["name"], decide, detail), flush=True)

    def _apply_reject(self):
        """被否掉的窗口：打印否决原因或总分（便于调参）。"""
        judge = self.detector.last_judge or {}
        reason = judge.get("veto") or "未达门限"
        return "原因=%s score=%.2f hits=%d" % (reason, judge.get("score", 0.0),
                                               judge.get("hits", 0))

    def _apply_selfcheck(self):
        """合成集自检：逐条判决 + 汇总召回/误报/延迟。"""
        cases = build_cases(self.config.get("synth") or {})
        stats = {"pos": [0, 0], "neg": [0, 0], "kind": {}}
        latencies = []
        for case in cases:
            events, _ = self._apply_detect(case["wave"])
            hit = bool(events)
            bucket = stats["pos"] if case["label"] else stats["neg"]
            bucket[0] += int(hit)
            bucket[1] += 1
            if case["label"] and hit:
                latencies.append(events[0]["decide_ms"] - case["onset_ms"])
            if not case["label"]:
                kind = stats["kind"].setdefault(case["kind"], [0, 0])
                kind[0] += int(hit)
                kind[1] += 1
            self._apply_line(case, events)
        self._apply_report(stats, latencies)

    def _apply_report(self, stats, latencies):
        """打印召回/误报率/各类误报率/平均判决延迟，并标注是否达标。"""
        recall = stats["pos"][0] / max(stats["pos"][1], 1)
        false_rate = stats["neg"][0] / max(stats["neg"][1], 1)
        print("-" * 78)
        print("[汇总] 正样本召回 %.3f (%d/%d) | 负样本误报率 %.3f (%d/%d)"
              % (recall, stats["pos"][0], stats["pos"][1],
                 false_rate, stats["neg"][0], stats["neg"][1]))
        parts = ["%s %.2f(%d/%d)" % (KIND_NAMES.get(kind, kind), hits / max(total, 1), hits, total)
                 for kind, (hits, total) in stats["kind"].items()]
        print("  各类负样本误报率: " + "  ".join(parts))
        print("  平均判决延迟 %.0f ms（候选起点 -> 出事件，判决窗 %.0f ms）"
              % (float(np.mean(latencies)) if latencies else 0.0, self.window_ms))
        print("  验收: 召回>=0.90 [%s] | 误报<=0.10 [%s]"
              % ("PASS" if recall >= 0.90 else "FAIL",
                 "PASS" if false_rate <= 0.10 else "FAIL"))

    def _apply_files(self, paths):
        """逐文件检测并打印事件，末尾打印命中文件数。"""
        detected = 0
        for path in paths:
            events, frames = self._apply_detect(self._apply_wav(path))
            detected += int(bool(events))
            print("[%s] 帧数=%d 事件数=%d" % (os.path.basename(path), frames, len(events)),
                  flush=True)
            for event in events:
                print("    " + self._apply_format(event), flush=True)
        print("[汇总] 文件 %d 个，检出玻璃破碎 %d 个" % (len(paths), detected))

    def run(self):
        """按 YAML 的 eval 段选择：单文件 / 目录批量 / 合成自检。"""
        eval_cfg = self.config.get("eval") or {}
        wav = (eval_cfg.get("wav") or "").strip()
        wav_dir = (eval_cfg.get("wav_dir") or "").strip()
        if wav:
            self._apply_files([wav])
        elif wav_dir:
            paths = sorted(glob.glob(os.path.join(wav_dir, "**", "*.wav"), recursive=True))
            if not paths:
                raise SystemExit("目录下没有 wav: %s" % wav_dir)
            self._apply_files(paths)
        else:
            self._apply_selfcheck()


RUNNER = RunnerGlassDetect  # 供 KWS/train.py 统一入口按 --engine 分发


def main():
    RunnerGlassDetect(load_config("kws_glass_detect")).run()


if __name__ == "__main__":
    main()
