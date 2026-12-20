# Qwen3-TTS 使用说明（0.6B / 1.7B CustomVoice）

本项目用 Qwen3-TTS 合成 18 个关键词的多音色正样本，作为 edge-tts 之外的第二个 TTS 来源。
这里记录两套权重的获取、调用、切换与注意事项。

> 权重文件（0.6B 约 1.8GB、1.7B 约 3.8GB）**不进 Git 仓库**：GitHub 单文件上限 100MB、
> Release 资产上限 2GB、Git LFS 免费额度 1GB，都放不下。请按下面第 1 节自行下载，
> 或使用官方仓库（本项目已经验证过可直接下载）。

---

## 1. 获取模型

### 1.1 官方仓库

| 规模 | HuggingFace 仓库 | 本地目录 |
|---|---|---|
| 0.6B | `Qwen/Qwen3-TTS-12Hz-0.6B-CustomVoice` | `models/qwen3tts-0.6b-custom` |
| 1.7B | `Qwen/Qwen3-TTS-12Hz-1.7B-CustomVoice` | `models/qwen3tts-1.7b-custom` |

### 1.2 下载命令

主环境或 `.venv_tts` 里都可以（需要 `huggingface_hub`）：

```powershell
$py = "d:\learning\audio_sed_detection\train\kws\.venv_tts\Scripts\python.exe"

# 0.6B
& $py -c "from huggingface_hub import snapshot_download; snapshot_download('Qwen/Qwen3-TTS-12Hz-0.6B-CustomVoice', local_dir=r'd:\learning\audio_sed_detection\train\kws\models\qwen3tts-0.6b-custom')"

# 1.7B
& $py -c "from huggingface_hub import snapshot_download; snapshot_download('Qwen/Qwen3-TTS-12Hz-1.7B-CustomVoice', local_dir=r'd:\learning\audio_sed_detection\train\kws\models\qwen3tts-1.7b-custom')"
```

国内网络慢时先设镜像：

```powershell
$env:HF_ENDPOINT = "https://hf-mirror.com"
```

下载完成后目录应是：

```
models/qwen3tts-1.7b-custom/
  model.safetensors          3.83 GB
  config.json  generation_config.json  tokenizer_config.json
  vocab.json  merges.txt  preprocessor_config.json
  speech_tokenizer/          # 声学 tokenizer，缺了会加载失败
  .cache/                    # huggingface 缓存索引，可删
```

校验：`model.safetensors` 大小 3,833,402,552 字节；两套模型合计 13 个条目。

### 1.3 备用：从 GitHub Release 分卷获取（1.7B）

1.7B 权重 3.83GB 超过 Release 单资产 2GB 限制，如本项目发布过 Release，
会按 1.9GB 切成三卷（0.6B 约 1.75GB，可单卷）：

| 分卷 | 大小（字节） | sha256（前 16 位） |
|---|---:|---|
| `model.safetensors.part01` | 1,900,000,000 | `40ee93851d7320da` |
| `model.safetensors.part02` | 1,900,000,000 | `5c3f240f5c413b83` |
| `model.safetensors.part03` | 33,402,552 | `fee6d9048ae87853` |
| 整文件 | 3,833,402,552 | `38b1d5971bdbd982…b2f5137` |

Windows 下拼回：

```powershell
cd <下载目录>
cmd /c copy /b model.safetensors.part01+model.safetensors.part02+model.safetensors.part03 model.safetensors
Get-FileHash model.safetensors -Algorithm SHA256   # 与上表整文件 sha256 对比
Move-Item model.safetensors models\qwen3tts-1.7b-custom\model.safetensors
```

Linux/macOS：

```bash
cat model.safetensors.part0{1,2,3} > model.safetensors
sha256sum model.safetensors
```

拼接后大小必须正好 3,833,402,552 字节，否则权重会被 `from_pretrained` 判为损坏。

---

## 2. 安装依赖

Qwen3-TTS 与训练环境隔离，装在 `kws/.venv_tts`：

```powershell
cd d:\learning\audio_sed_detection\train\kws
python -m venv .venv_tts
& .\.venv_tts\Scripts\python.exe -m pip install -U pip
& .\.venv_tts\Scripts\python.exe -m pip install qwen-tts soundfile numpy
& .\.venv_tts\Scripts\python.exe -c "from qwen_tts import Qwen3TTSModel; print('ok')"
```

验证可用的中文音色（不同规模列表可能不同）：

```powershell
& .\.venv_tts\Scripts\python.exe -c "from qwen_tts import Qwen3TTSModel; m=Qwen3TTSModel.from_pretrained(r'models\qwen3tts-1.7b-custom', device_map='cpu'); print(m.get_supported_speakers())"
```

本项目用到的 5 个中文音色：`vivian`、`serena`、`uncle_fu`、`dylan`（北京）、`eric`（四川）。

---

## 3. 最小调用示例

```python
import numpy as np
import soundfile as sf
import torch
from qwen_tts import Qwen3TTSModel

model = Qwen3TTSModel.from_pretrained(
    r"models/qwen3tts-1.7b-custom",
    device_map="cpu",          # 4GB 显存建议 cpu；显存 >=8GB 可填 "cuda"
    dtype=torch.float32,
)

wavs, sr = model.generate_custom_voice(
    text=["救命啊，有人打我，救命"],
    speaker=["vivian"],
    language=["Chinese"],
    non_streaming_mode=True,   # 批量合成必须 True，逐句生成、方便落盘
)

wav = np.asarray(wavs[0], dtype=np.float32)
sf.write("demo.wav", wav, sr)   # 采样率以返回的 sr 为准（常见 24k）
print(wav.shape, sr)
```

要点：

- `text`、`speaker`、`language` 都是**列表**，长度必须一致，支持一次多条；
- 返回 `(wavs, sample_rate)`，`wavs[i]` 是 float32 波形；
- 输出采样率**不是 16k**，落盘后由 `build_features.py` 统一重采样到 16k 单声道；
- `non_streaming_mode=False` 是流式生成，本项目不用。

---

## 4. 批量合成脚本（本项目用法）

脚本：[synth_qwen.py](../KWS/task/alarm_kws/dataset/synth_qwen.py)

```powershell
cd d:\learning\audio_sed_detection\train\kws
$py = ".\.venv_tts\Scripts\python.exe"

# 0.6B，5 音色 × 14 模板 × 18 词（首次/补量都跑这条）
& $py -m KWS.task.alarm_kws.dataset.synth_qwen --templates 14

# 换 1.7B
& $py -m KWS.task.alarm_kws.dataset.synth_qwen --model models\qwen3tts-1.7b-custom --templates 14

# 只补某几个词（长词合成慢，可单独跑）
& $py -m KWS.task.alarm_kws.dataset.synth_qwen --words 有没有道德,叫保安,什么素质 --templates 14

# 清空旧 manifest 重来（wav 文件不会删）
& $py -m KWS.task.alarm_kws.dataset.synth_qwen --templates 14 --clear
```

| 参数 | 默认 | 说明 |
|---|---|---|
| `--model` | `models/qwen3tts-0.6b-custom` | 换 1.7B 就指到对应目录 |
| `--out` | `data/tts_qwen` | 输出根目录 |
| `--device` | `cpu` | 4GB 显存建议 cpu |
| `--words` | `all` | 逗号分隔指定关键词 |
| `--speakers` | `5` | 使用前 N 个可用中文音色 |
| `--templates` | `14` | 每个词用前 N 条模板（最多 14） |
| `--clear` | 关 | 清空 manifest 重写 |

产物：

```
data/tts_qwen/<speaker>/<keyword>_<模板号>.wav
data/tts_qwen/manifest.jsonl      每行 {wav, keyword, text, spk, source, duration}
```

模板共 14 条，覆盖独立词、动作上下文、情绪拖音：

```
{word} / {word}！/ {word}啊！/ 他要{word} / 你敢{word} / 快{word} /
警察来了，{word} / 大家快来看，有人{word} / 你再不停手我就要{word} /
{word}啊啊啊 / 你别这样，{word} / 我求求你别{word} /
救命啊，有人打我，{word} / 住手，不要打了，{word}
```

脚本用 `_next_index()` 扫已有文件取下一个模板号，**支持断点续跑、不覆盖**；
manifest 行缓冲，中断也保留已合成条目。

---

## 5. 接进训练流程

```powershell
# 1) 合并 Qwen + 网络真实片段 -> data/work/tts_extra_train.jsonl
& "D:\LenovoSoftstore\Install\anaconda3\python.exe" -m KWS.task.alarm_kws.dataset.extra_positives

# 2) 单独构建补充特征包（不动主特征包）
& "D:\LenovoSoftstore\Install\anaconda3\python.exe" -m KWS.task.alarm_kws.dataset.features --split extra_pos

# 3) 训练时自动并入（日志会打印 [data] 并入补充正样本 N 条）
& "D:\LenovoSoftstore\Install\anaconda3\python.exe" -m KWS.train --task=alarm_kws --config=kws_ctc_baseline.yaml --engine=engine.runner_ctc_baseline --mode=train
```

`build_features.py` 会把 TTS 输出统一重采样到 16k、单声道、计算 Log-Mel；
单元数 <4 的条目在 `build_extra_positives.py` 里直接丢弃。

---

## 6. 性能与选型参考

| | 0.6B | 1.7B |
|---|---|---|
| 权重大小 | 约 1.8GB | 3.83GB |
| CPU 每句耗时（14 模板平均） | 1~3s | 约 3 倍（3~9s） |
| 4GB 显存 | fp32 不可行（约 2.4GB + 激活，勉强） | 不可行（fp32 约 6.8GB） |
| 建议 | 日常批量合成 | 追求音质/做对比实验时用 |

本项目的实际选择：**批量合成用 0.6B**（1620 条跑了约 3 小时），1.7B 用于验证"更大 TTS 是否值得"，
未进入训练主流程。

---

## 7. 重要教训：TTS 数据比例不能高

本项目 v3 实验用 1524 条补充正样本（其中 Qwen 占 96%）重训，结果：

- dev CTC 0.4254 → 0.4173（变好）
- 跨音色召回 0.935 → **0.868**（变差）
- 65 条真实影视片段上的置信度 -0.392 → -0.574（同样变差）

结论：TTS 音色/韵律过于单一，比例过高会把声学模型拉向 TTS 域。
建议补充样本控制在训练集 1%~5% 以内，并且**只按召回/FA 验收，不看 dev loss**。
详见 [kws_tutorial.md](kws_tutorial.md) 的 7.3.1 与踩坑第 13 条。

---

## 8. 常见问题

| 现象 | 原因/处理 |
|---|---|
| `from_pretrained` 报缺文件 | 缺 `speech_tokenizer/` 或 `vocab.json`，重新 `snapshot_download` |
| CUDA out of memory | 4GB 卡改用 `--device cpu`；或换 0.6B |
| 首次加载很慢 | 需要把 3.83GB 权重读进内存，CPU 上约 30~60s，属正常 |
| 合成结果静音/截断 | 文本里混入英文标点或过短；换模板重试 |
| 中文音色名不可用 | 用 `get_supported_speakers()` 看实际列表，脚本会自动取可用交集 |
| 下载中断 | `snapshot_download` 自带断点续传，重跑即可 |
| 想删下载缓存 | 删 `models/*/.cache`，不影响加载 |

---

## 9. 许可

Qwen3-TTS 权重与代码遵循其官方许可（Apache-2.0 及模型卡附加条款），商用前请阅读
仓库内 `README.md`（模型卡）与 Qwen 官方许可说明。本项目仅将其用于数据增广。
