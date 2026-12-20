"""训练入口。

用法(在 kws/ 目录下):
    python -m KWS.train

训练参数统一在 KWS/task/alarm_kws/config/kws_ctc_baseline.yaml 的 train 段，
由 engine/runner_ctc_baseline.py 读取。
"""
from KWS.task.alarm_kws.config import load_config
from KWS.task.alarm_kws.engine.runner_ctc_baseline import RunnerCtcBaseline


def main():
    RunnerCtcBaseline(load_config("kws_ctc_baseline")).train()


if __name__ == "__main__":
    main()
