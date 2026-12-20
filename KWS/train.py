"""统一入口：按 --task / --engine / --config / --mode 分发到对应 Runner。

用法（在 kws/ 目录下，已设 PYTHONPATH）：

    # 训练（CTC 基线）
    python -m KWS.train --task=alarm_kws --config=kws_ctc_baseline.yaml \
        --engine=engine.runner_ctc_baseline --mode=train

    # 推理/评估（同一份 YAML 的 infer 段）
    python -m KWS.train --task=alarm_kws --config=kws_ctc_baseline.yaml \
        --engine=engine.runner_ctc_baseline --mode=infer

    # 其余模型同理：engine.runner_ctc_cdc / engine.runner_rnnt_mfs
    python -m KWS.train --task=alarm_kws --config=kws_rnnt_mfs.yaml \
        --engine=engine.runner_rnnt_mfs --mode=infer

    # 解码器移植校验（RunnerCheckKwstream 的入口方法叫 run）
    python -m KWS.train --task=alarm_kws --config=kws_kwstream_check.yaml \
        --engine=engine.runner_check_kwstream --mode=run

参数含义：
    --task    KWS.task 下的任务包名（默认 alarm_kws）
    --config  该任务 config/ 目录下的 YAML 文件名，也接受绝对路径
    --engine  该任务包内的引擎模块（默认 engine.runner_ctc_baseline）
    --mode    调用 Runner 的哪个方法：train / infer / run（默认 train）
"""
import argparse
import importlib


def _apply_parser():
    """命令行参数：任务、引擎、配置、模式。"""
    parser = argparse.ArgumentParser(description="KWS 统一入口（训练 / 推理 / 校验）")
    parser.add_argument("--task", default="alarm_kws", help="KWS.task 下的任务包名")
    parser.add_argument("--config", default="kws_ctc_baseline.yaml", help="config 目录下的 YAML")
    parser.add_argument("--engine", default="engine.runner_ctc_baseline",
                        help="任务包内的引擎模块，如 engine.runner_ctc_cdc")
    parser.add_argument("--mode", default="train", choices=["train", "infer", "run"],
                        help="要调用的 Runner 方法")
    return parser.parse_args()


def _apply_runner(args):
    """按 --task/--engine 动态导入 Runner 类，并用 --config 指定的 YAML 构造。"""
    package = "KWS.task.%s" % args.task
    module = importlib.import_module("%s.%s" % (package, args.engine))
    config_module = importlib.import_module("%s.config" % package)
    runner_class = getattr(module, "RUNNER")
    return runner_class(config_module.load_config(args.config))


def main():
    """解析参数 -> 构造 Runner -> 调用 --mode 指定的方法。"""
    args = _apply_parser()
    runner = _apply_runner(args)
    entry = getattr(runner, args.mode, None)
    if not callable(entry):
        raise SystemExit("%s 没有 %s() 方法" % (type(runner).__name__, args.mode))
    entry()


if __name__ == "__main__":
    main()
