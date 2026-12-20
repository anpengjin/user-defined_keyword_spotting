"""全局配置：路径、声学特征、模型与训练超参，以及 engine 各 runner 的 YAML 参数。

包结构为 KWS/task/alarm_kws/config/__init__.py，因此工程根目录 = 本目录上溯四层。
运行参数（ckpt、样本数、FA 目标等）不再走命令行，统一放在本目录的
`kws_ctc_baseline.yaml` / `kws_ctc_cdc.yaml` / `kws_rnnt_mfs.yaml` /
`kws_kwstream_check.yaml`：每个模型一个 YAML，训练段与推理段写在同一个文件里，
由 `load_config("kws_ctc_baseline")` 读取。
"""
import os

CONFIG_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(
    os.path.dirname(os.path.dirname(os.path.dirname(CONFIG_DIR)))
)
DATA_ROOT = os.path.join(PROJECT_ROOT, "data")
RAW_DIR = os.path.join(DATA_ROOT, "raw")
EXTRACT_DIR = os.path.join(DATA_ROOT, "extracted")
WORK_DIR = os.path.join(DATA_ROOT, "work")
TTS_DIR = os.path.join(DATA_ROOT, "tts")
RUN_DIR = os.path.join(PROJECT_ROOT, "run")


def load_config(name):
    """读取 config/ 下的 YAML 参数（不带后缀自动补 .yaml），返回 dict。"""
    import yaml  # 延迟导入：只用路径常量时无需依赖 pyyaml

    filename = name if name.endswith((".yaml", ".yml")) else name + ".yaml"
    path = filename if os.path.isabs(filename) else os.path.join(CONFIG_DIR, filename)
    with open(path, encoding="utf-8") as handle:
        return yaml.safe_load(handle) or {}


MANIFEST_TRAIN = os.path.join(WORK_DIR, "manifest_train.jsonl")
MANIFEST_DEV = os.path.join(WORK_DIR, "manifest_dev.jsonl")
MANIFEST_EVAL_POS = os.path.join(WORK_DIR, "manifest_eval_pos.jsonl")
MANIFEST_EVAL_NEG = os.path.join(WORK_DIR, "manifest_eval_neg.jsonl")
MANIFEST_EVAL_HARDNEG = os.path.join(WORK_DIR, "manifest_eval_hardneg.jsonl")
# Qwen3-TTS 合成 + 网络真实片段挖掘出的补充正样本(并入训练集)
MANIFEST_EXTRA_TRAIN = os.path.join(WORK_DIR, "tts_extra_train.jsonl")
VOCAB_PATH = os.path.join(WORK_DIR, "vocab.json")
CMVN_PATH = os.path.join(WORK_DIR, "cmvn.npz")

# 离线特征包：manifest 的每个 split 对应一个目录(分片 f16 数据 + 索引)
FEATURE_DIR = os.path.join(WORK_DIR, "features")
DEFAULT_FEATURE_SHARD_MB = 512

AUDIO = {
    "sample_rate": 16000,
    "n_fft": 512,
    "win_length": 400,
    "hop_length": 160,
    "n_mels": 40,
    "f_min": 20.0,
    "f_max": 7600.0,
    "log_floor": 1e-6,
}

MODEL = {
    "conv_channels": 48,
    "gru_hidden": 192,
    "gru_layers": 2,
    "time_stride": 2,
    "dropout": 0.15,
}

# 大模型变体：卷积层不动，主要加宽 GRU(192->640)，参数量约 4.8M
MODEL_LARGE = {
    "conv_channels": 48,
    "gru_hidden": 640,
    "gru_layers": 2,
    "time_stride": 2,
    "dropout": 0.15,
}

# 中等宽度变体：用于定位"宽 GRU 不收敛"的临界宽度
MODEL_MID = {
    "conv_channels": 48,
    "gru_hidden": 384,
    "gru_layers": 2,
    "time_stride": 2,
    "dropout": 0.15,
}

# 实际可训练的大模型：conv 96 + GRU 512×2(约 4.25M)
# 注意: GRU hidden>512 时 cuDNN 走向量宽 kernel，本机实测无法收敛，故上限取 512
MODEL_BIG = {
    "conv_channels": 96,
    "gru_hidden": 512,
    "gru_layers": 2,
    "time_stride": 2,
    "dropout": 0.15,
}

MODEL_VARIANTS = {"small": MODEL, "mid": MODEL_MID, "big": MODEL_BIG, "large": MODEL_LARGE}
# CDC-KWS 对照实验：在 small 基础上加一个卷积层后的辅助 CTC 头(ICTC)
MODEL_VARIANTS["small_cdc"] = dict(MODEL, aux=True)
# MFS 对照实验：在 small 基础上加 Transducer 分支(预测网络+联合网络，CTC+RNN-T 联合训练)
MODEL_VARIANTS["small_rnnt"] = dict(MODEL, rnnt=True)
# 同上但评估时冻结 CTC 主干(只训 Transducer 分支)，用于隔离 CTC 头漂移
MODEL_VARIANTS["small_rnnt_frozen"] = dict(MODEL, rnnt=True)
CKPT_SMALL = os.path.join(RUN_DIR, "ctc_small.pt")
CKPT_MID = os.path.join(RUN_DIR, "ctc_mid.pt")
CKPT_BIG = os.path.join(RUN_DIR, "ctc_big.pt")
CKPT_LARGE = os.path.join(RUN_DIR, "ctc_large.pt")
CKPT_SMALL_CDC = os.path.join(RUN_DIR, "ctc_small_cdc.pt")
CKPT_SMALL_RNNT = os.path.join(RUN_DIR, "ctc_small_rnnt.pt")
CKPT_SMALL_RNNT_FROZEN = os.path.join(RUN_DIR, "ctc_small_rnnt_frozen.pt")
CKPT_BY_ARCH = {
    "small": CKPT_SMALL, "mid": CKPT_MID, "big": CKPT_BIG, "large": CKPT_LARGE,
    "small_cdc": CKPT_SMALL_CDC, "small_rnnt": CKPT_SMALL_RNNT,
    "small_rnnt_frozen": CKPT_SMALL_RNNT_FROZEN,
}
# 默认评估/导出用小模型 ckpt，兼容既有脚本
CKPT_PATH = CKPT_SMALL

TRAIN = {
    "batch_size": 96,
    # 单批总帧数上限，防止长音频桶在 4GB 显卡上显存溢出
    "max_frames": 36000,
    "num_workers": 6,
    "prefetch_factor": 4,
    "lr": 4e-4,
    "weight_decay": 1e-4,
    "epochs": 20,
    "warmup_steps": 800,
    "grad_clip": 5.0,
    "specaug_freq_masks": 2,
    "specaug_time_masks": 2,
    "specaug_freq_width": 6,
    "specaug_time_width": 10,
    "seed": 2026,
    # 每个 epoch 从长语料中随机采样的时长(小时)，0 表示用全量
    "epoch_hours": 0.0,
    # 是否启用 AMP 混合精度；大模型 GRU 在 fp16 下可能溢出，可关掉
    "amp": True,
}

AUGMENT = {
    "speed_rates": [0.9, 1.0, 1.0, 1.1],
    "snr_db_range": [0.0, 20.0],
    "reverb_prob": 0.25,
    "augment_prob": 0.8,
    "telephone_prob": 0.1,
    "gain_db_range": [-8.0, 6.0],
}

# 海康报警盒(DS-PEA206-GXD 等)固定关键词，共 18 个
KEYWORDS = [
    "救命",
    "打死你",
    "弄死你",
    "打架了",
    "我要报警",
    "打死他",
    "别打我",
    "别打了",
    "往死里打",
    "打不死你",
    "谁来救救我",
    "你服不服",
    "你去死",
    "求求你",
    "凶什么凶",
    "什么素质",
    "有没有道德",
    "叫保安",
]

# 兼容单关键词脚本；列表形式供批量解码/评估使用
KEYWORD = KEYWORDS[0]
