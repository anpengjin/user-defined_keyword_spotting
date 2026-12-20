"""engine 包：训练与推理入口。

每个模型一个文件，训练与推理合在同一个 Runner 类里；参数全部来自
KWS/task/alarm_kws/config/*.yaml（同一模型的训练段与推理段写在同一个 YAML）：

    runner_ctc_baseline.py   RunnerCtcBaseline   config/kws_ctc_baseline.yaml
    runner_ctc_cdc.py        RunnerCtcCdc        config/kws_ctc_cdc.yaml
    runner_rnnt_mfs.py       RunnerRnntMfs       config/kws_rnnt_mfs.yaml
    runner_check_kwstream.py RunnerCheckKwstream config/kws_kwstream_check.yaml

统一用法（通过 KWS/train.py 分发，train / infer / run 三种模式）：
    python -m KWS.train --task=alarm_kws --config=kws_ctc_baseline.yaml \
        --engine=engine.runner_ctc_baseline --mode=train
或直接用类：
    python -c "from KWS.task.alarm_kws.config import load_config; \
from KWS.task.alarm_kws.engine import RunnerCtcBaseline; \
RunnerCtcBaseline(load_config('kws_ctc_baseline')).train()"
"""
from KWS.task.alarm_kws.engine.runner_check_kwstream import RunnerCheckKwstream
from KWS.task.alarm_kws.engine.runner_ctc_baseline import RunnerCtcBaseline
from KWS.task.alarm_kws.engine.runner_ctc_cdc import RunnerCtcCdc
from KWS.task.alarm_kws.engine.runner_rnnt_mfs import RunnerRnntMfs

__all__ = [
    "RunnerCheckKwstream",
    "RunnerCtcBaseline",
    "RunnerCtcCdc",
    "RunnerRnntMfs",
]
