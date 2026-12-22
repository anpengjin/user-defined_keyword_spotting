"""sed.engine 包：玻璃破碎检测入口。

    runner_glass_detect.py  RunnerGlassDetect  config/kws_glass_detect.yaml

统一用法（通过 KWS/train.py 分发，本任务只有 run 一种模式）：
    python -m KWS.train --task=sed --config=kws_glass_detect.yaml \
        --engine=engine.runner_glass_detect --mode=run
或直接用类：
    python -c "from KWS.task.sed.config import load_config; \
from KWS.task.sed.engine import RunnerGlassDetect; \
RunnerGlassDetect(load_config('kws_glass_detect')).run()"
"""
from KWS.task.sed.engine.runner_glass_detect import RunnerGlassDetect

__all__ = ["RunnerGlassDetect"]
