"""sed 任务配置：路径常量与 YAML 读取。

包结构为 KWS/task/sed/config/__init__.py，因此工程根目录 = 本目录上溯四层。
玻璃破碎检测是纯传统信号处理，所有阈值、权重、窗口长度都放在
`kws_glass_detect.yaml` 里（audio / feature / detector / synth / eval 五段），
由 `load_config("kws_glass_detect")` 读取，改参数不需要动代码。
"""
import os

CONFIG_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(
    os.path.dirname(os.path.dirname(os.path.dirname(CONFIG_DIR)))
)
RUN_DIR = os.path.join(PROJECT_ROOT, "run")
DEFAULT_CONFIG = "kws_glass_detect"


def load_config(name):
    """读取 config/ 下的 YAML 参数（不带后缀自动补 .yaml），返回 dict。"""
    import yaml  # 延迟导入：只用路径常量时无需依赖 pyyaml

    filename = name if name.endswith((".yaml", ".yml")) else name + ".yaml"
    path = filename if os.path.isabs(filename) else os.path.join(CONFIG_DIR, filename)
    with open(path, encoding="utf-8") as handle:
        return yaml.safe_load(handle) or {}
