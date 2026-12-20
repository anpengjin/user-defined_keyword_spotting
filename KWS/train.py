"""训练入口。

用法(在 kws/ 目录下):
    python -m KWS.train

训练参数统一在 KWS/task/alarm_kws/config/train.yaml，由 engine/runner_train_ctc.py 读取。
"""
from KWS.task.alarm_kws.engine.runner_train_ctc import main

if __name__ == "__main__":
    main()
