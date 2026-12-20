"""engine 包：训练与评估入口。

每个文件实现一个 Runner 类，参数全部来自 KWS/task/alarm_kws/config/*.yaml：

    runner_train_ctc.py      RunnerTrainCtc       config/train.yaml
    runner_eval_far.py       RunnerEvalFar        config/eval_far.yaml
    runner_eval_decoder.py   RunnerEvalDecoder    config/eval_decoder.yaml
    runner_eval_cdc.py       RunnerEvalCdc        config/eval_cdc.yaml
    runner_eval_mfs.py       RunnerEvalMfs        config/eval_mfs.yaml
    runner_check_kwstream.py RunnerCheckKwstream  config/check_kwstream.yaml

统一用法：
    python -m KWS.task.alarm_kws.engine.<runner_xxx>
或
    python -c "from KWS.task.alarm_kws.config import load_config; \
from KWS.task.alarm_kws.engine import RunnerEvalFar; RunnerEvalFar(load_config('eval_far')).run()"
"""
from KWS.task.alarm_kws.engine.runner_check_kwstream import RunnerCheckKwstream
from KWS.task.alarm_kws.engine.runner_eval_cdc import RunnerEvalCdc
from KWS.task.alarm_kws.engine.runner_eval_decoder import RunnerEvalDecoder
from KWS.task.alarm_kws.engine.runner_eval_far import RunnerEvalFar
from KWS.task.alarm_kws.engine.runner_eval_mfs import RunnerEvalMfs
from KWS.task.alarm_kws.engine.runner_train_ctc import RunnerTrainCtc

__all__ = [
    "RunnerCheckKwstream",
    "RunnerEvalCdc",
    "RunnerEvalDecoder",
    "RunnerEvalFar",
    "RunnerEvalMfs",
    "RunnerTrainCtc",
]
