"""训练入口。

用法(在 kws/ 目录下):
    python -m KWS.train --arch small --epochs 20
"""
from KWS.task.alarm_kws.engine.runner_ctc import main

if __name__ == "__main__":
    main()
