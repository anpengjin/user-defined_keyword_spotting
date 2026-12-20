# 中文报警关键词唤醒（KWS）训练全流程教程

本文完整记录本项目（18 个报警盒关键词的检出）的方案设计、数据构建、模型结构、训练与增强、
解码算法、评估口径、导出部署，以及一路上踩过的坑。目标读者是接手这个仓库、想从零复现或改进的同学。

- 工程根目录：`kws/`
- 主训练环境：`D:\LenovoSoftstore\Install\anaconda3\python.exe`（Python 3.12.4 / torch 2.5.0+cu121 / torchaudio 2.5.0 / numpy 1.26.4 / numba 0.59.1 / RTX 3050 Laptop 4GB）
- TTS & ASR 环境：`kws/.venv_tts`（`qwen-tts`、`faster-whisper`）
- 所有命令都要先设置：`$env:PYTHONPATH='d:\learning\audio_sed_detection\train\kws'`

---

## 1. 方案总览

### 1.1 任务定义

报警盒对 18 个固定关键词做**关键词检出（Keyword Spotting）**，不是语音识别、也不是整句分类：

```
救命 打死你 弄死你 打架了 我要报警 打死他 别打我 别打了 往死里打 打不死你
谁来救救我 你服不服 你去死 求求你 凶什么凶 什么素质 有没有道德 叫保安
```

验收看两个数：

1. **逐词召回率**：每个词的正样本里，有多少能被检出（阈值按误唤醒预算反推）。
2. **整机误唤醒**：把 18 个词并行挂上，在连续真实语音流里每小时/每 24 小时误触发几次（FA/24h）。

### 1.2 技术路线：声韵母 CTC + 关键词-填充解码

没有采用"18 类分类器"或"整句 ASR"，原因：

- 分类器无法做**流式、任意位置**的触发，且新增关键词必须重训；
- 整句 ASR 在 4GB 端侧算力/内存下代价过高；
- 关键词-填充（keyword-filler）只需要**关键词的发音序列**，换词只改解码配置，不动模型。

整体结构：

```
离线训练                                   端侧/评估推理
─────────                                  ─────────────
音频(16k)                                  麦克风音频(16k)
  │ Log-Mel(40 维, 10ms 帧移)                 │ Log-Mel(同参数)
  ▼                                          ▼
离线 f16 特征分片(memmap)                  全局 CMVN
  │ 桶采样 + mel 域增强 + SpecAug             │
  ▼                                          ▼
CTCNet(conv×4 → GRU×2 → Linear)  ──────►   CTCNet(ONNX/int8)
  │ CTC loss(blank=0, 声韵母 154 类)          │ 声韵母后验 [T,154]
  ▼                                          ▼
run/ctc_*.pt                              关键词-填充 Viterbi(18 路)
                                             │ 置信度曲线 + 峰值抑制
                                             ▼
                                          阈值(按 FA 预算标定) → 触发
```

### 1.3 为什么用"声韵母"而不是汉字/音节

- 汉字词表太大（关键词里"救命""弄死你"等组合无穷），声韵母是有限闭集；
- 单元只有 154 个（21 声母 + 韵母×5 声调 + blank），小模型就能学稳；
- 关键词天然是声韵母序列，例如：

| 关键词 | 单元序列 |
|---|---|
| 救命 | `j iu4 m ing4` |
| 打死你 | `d a3 s i3 n i3` |
| 叫保安 | `j iao4 b ao3 an1` |

标签由 `pypinyin` 自动生成（[label.py](../KWS/task/alarm_kws/label.py)），韵母做规范化
（`iou→iu`、`uei→ui`、`uen→un`），轻声统一记为声调 5。

### 1.4 仓库脚本地图

| 阶段 | 脚本 | 作用 |
|---|---|---|
| 数据下载 | [download.py](../KWS/task/alarm_kws/dataset/download.py) | ModelScope 高速源下载/断点续传/流式解压 AISHELL、MUSAN、RIR、Primewords、KeSpeech |
| 语料准备 | [corpus.py](../KWS/task/alarm_kws/dataset/corpus.py) | 解析标注 → 拼音单元 → 词表 → 各 split manifest |
| 正样本合成 | [synth_edge.py](../KWS/task/alarm_kws/dataset/synth_edge.py) | edge-tts 多音色/多韵律合成 18 词 |
| 正样本合成 | [synth_qwen.py](../KWS/task/alarm_kws/dataset/synth_qwen.py) | Qwen3-TTS 0.6B 第二套音色/模板 |
| 真实正样本 | [fetch_web.py](../KWS/task/alarm_kws/dataset/fetch_web.py) | yt-dlp 搜索 + 下载影视/短剧音轨 |
| 真实正样本 | [mine_positive.py](../KWS/task/alarm_kws/dataset/mine_positive.py) | faster-whisper 转写 + 关键词命中切片 |
| 真实正样本 | [mine_subs.py](../KWS/task/alarm_kws/dataset/mine_subs.py) | 用 YouTube 自动字幕挖片段（备用方案） |
| 合并 | [extra_positives.py](../KWS/task/alarm_kws/dataset/extra_positives.py) | Qwen + 网络片段 → `tts_extra_train.jsonl` |
| 特征 | [features.py](../KWS/task/alarm_kws/dataset/features.py) | 波形 → float16 Log-Mel 分片 + CMVN + 噪声 mel 库 |
| 训练 | [train.py](../KWS/train.py) | 流式 CTC 训练（AMP/桶采样/验证/保存） |
| 解码 | [decode_keyword.py](../KWS/task/alarm_kws/search/decode_keyword.py) | 关键词-填充 Viterbi（numba 批量） |
| 二阶段 | [stage2.py](../KWS/task/alarm_kws/search/stage2.py) | 19 类窗口校验网络（可选） |
| 评估 | [runner_ctc_baseline.py](../KWS/task/alarm_kws/engine/runner_ctc_baseline.py) | 召回 + 整机 FA/24h + 阈值标定（训练与推理同文件） |
| 导出 | [export.py](../KWS/export.py) | ONNX(fp32) + int8 权重包 |
| 演示 | [infer.py](../KWS/infer.py) | 模拟盒端 2s 分块流式推理 |
| 解码对比 | [runner_ctc_baseline.py](../KWS/task/alarm_kws/engine/runner_ctc_baseline.py) | 本项目 filler vs KWStreamingSearch CTC-FSD（`infer.decoders`） |
| CDC 复现 | [runner_ctc_cdc.py](../KWS/task/alarm_kws/engine/runner_ctc_cdc.py) | 辅助头训练 + 余弦一致性融合推理 |

### 1.5 目录结构（对齐 AudioEnhancer 的工程布局）

代码按"入口 / 网络 / 任务 / 引擎"四层拆分，入口脚本只做 CLI，网络定义只做张量流，
任务目录承载 config、数据集与解码，引擎目录放训练与评估流程：

```
kws/
├── KWS/                                  # 主包，所有命令以 python -m KWS.xxx 运行
│   ├── train.py                          # 训练入口  -> engine/runner_ctc_baseline.py
│   ├── infer.py                          # 流式推理演示
│   ├── export.py                         # ONNX + int8 导出
│   ├── net/
│   │   └── ctc/
│   │       ├── model.py                  # CTCNet（含 CDC 辅助头 / Transducer 分支）/ StreamingCTC
│   │       └── rnnt.py                   # RNNTHead（预测网络 + 联合网络）
│   ├── task/
│   │   └── alarm_kws/
│   │       ├── config.py                 # 路径、AUDIO/MODEL/TRAIN/AUGMENT/KEYWORDS
│   │       ├── label.py                  # 声韵母单元表、关键词 -> 单元序列
│   │       ├── dataset/
│   │       │   ├── data.py               # FeatureDataset / BucketSampler / collate
│   │       │   ├── augment.py            # mel 域增强
│   │       │   ├── download.py           # 数据下载
│   │       │   ├── corpus.py             # 标注 -> manifest
│   │       │   ├── synth_edge.py         # edge-tts 合成
│   │       │   ├── synth_qwen.py         # Qwen3-TTS 合成（需 .venv_tts）
│   │       │   ├── fetch_web.py          # yt-dlp 抓音轨
│   │       │   ├── mine_positive.py      # ASR 切真实片段（需 .venv_tts）
│   │       │   ├── mine_subs.py          # 字幕挖片段（备用）
│   │       │   ├── extra_positives.py    # 合成 + 真实片段合并
│   │       │   └── features.py           # 离线 f16 特征包
│   │       ├── search/
│   │       │   ├── decode_keyword.py     # 关键词-填充 Viterbi（本项目解码）
│   │       │   ├── kws_stream_search.py  # KWStreamingSearch CTC-FSD 批量复现（numba）
│   │       │   ├── trans_search.py       # RNNTStreamingSearch 批量复现（numba）
│   │       │   ├── kwstream/             # KWStreamingSearch 解码器移植版（对齐校验用）
│   │       │   └── stage2.py             # 二阶段窗口校验
│   │       └── engine/                   # 每个模型一个 Runner：train / infer，参数走 config/*.yaml
│   │           ├── runner_ctc_baseline.py   # RunnerCtcBaseline：CTC 基线训练 + filler/fsd 推理
│   │           ├── runner_ctc_cdc.py        # RunnerCtcCdc：辅助头训练 + CDC 融合推理
│   │           ├── runner_rnnt_mfs.py       # RunnerRnntMfs：Transducer 训练 + 三流推理
│   │           └── runner_check_kwstream.py # RunnerCheckKwstream：移植版 vs numba 对齐校验
├── docs/                                 # 教程与 TTS 用法
├── run/                                  # ckpt / ONNX / 日志
├── data/                                 # 数据集、特征包（不入库）
└── models/                               # TTS 权重（不入库）
```

运行约定：`cd kws` 后设 `$env:PYTHONPATH='<kws 绝对路径>'`，全部命令用 `python -m KWS.xxx`，
不再依赖把 `src/` 加进 PYTHONPATH。

---

## 2. 数据

### 2.1 数据来源与角色划分

| 数据 | 用途 | 说明 |
|---|---|---|
| AISHELL-1 train | 训练声学模型 | 约 178h 朗读语音，说话人 400+ |
| AISHELL-1 dev | 验证集（选模型） | 通过 CTC dev_loss 选 best |
| AISHELL-1 test | 误唤醒流（负样本） | 真实语音，不参与训练 |
| AISHELL-3 前 30 个说话人 | 误唤醒流（负样本） | 按说话人目录排序留出，避免和训练说话人重叠 |
| AISHELL-3 其余说话人 | 训练 | 多说话人、含韵律标注 |
| Primewords（采样 100h） | 误唤醒流（负样本） | 电话通道、朗读，贴近实际通话场景 |
| KeSpeech（采样 380h） | 误唤醒流（负样本） | 多方言、近/远场，覆盖真实家居噪声条件 |
| MUSAN | 训练期加噪 + 噪声 mel 库 | noise/music，离线转成 mel 库 |
| RIRS_NOISES | 混响（时间平滑近似） | 未直接做 RIR 卷积，用 mel 域平滑替代 |
| edge-tts 合成 | 训练 + 评估正样本 | 7 个训练音色、4 个评估音色，互斥 |
| Qwen3-TTS 合成 | 训练正样本（补充） | 5 个中文音色 × 14 模板 × 18 词 |
| 网络真实片段 | 训练正样本（补充） | 影视/短剧音轨 ASR 挖出的关键词片段 |

### 2.2 当前数据规模（实测）

| split | 条数 | 时长 | 音色/说话人 | 用途 |
|---|---:|---:|---:|---|
| train | 193,691 | 334.06 h | 535 | 训练（含 edge-tts 正样本） |
| dev | 14,326 | 18.09 h | 40 | 验证（CTC loss 选模型） |
| eval_pos | 2,880 | 1.69 h | 4（评估音色） | 逐词召回 |
| eval_neg | 309,185 | 522.74 h | 308 | 误唤醒流 / FA24 |
| eval_hardneg | 2,880 | 1.69 h | 4 | 预留（当前与 eval_pos 同源） |
| extra_pos | 1,524 | 1.57 h | 16 | 训练期并入的补充正样本 |

注意：`eval_neg` 的 522.74h 是 manifest 全量；受评估速度限制，当前所有评估实验都只跑了前
`neg_limit 20000` 条（约 9.1h），500h 全量流尚未跑完（见 8.4 的统计局限）。

### 2.3 manifest 与特征包格式

`prepare_corpus.py` 产出的每条 manifest 是：

```json
{"wav": "...wav", "spk": "S0002", "dur": 5.999,
 "units": ["er2","d","ui4","..."], "ids": [44,25,139,...]}
```

`build_features.py` 把它转成离线特征：

```
data/work/features/<split>/
    index.jsonl       每行: {"shard": 3, "offset": 12000, "frames": 599, "ids": [...], "dur": 5.99}
    feat_00003.f16    纯 float16 的 [frames, 40] 连续存储，按 512MB 切分片
data/work/cmvn.npz    train 分片统计出的全局 mean/std
data/work/noise_mels.npy  MUSAN 噪声的 mel 长条（训练加噪用）
```

当前特征包体积：train 6.3GB、eval_neg 14.4GB、dev 0.5GB、extra_pos 31MB。

**为什么离线做特征**：500h 级语料如果在线跑波形级增强（speed perturb/加噪/混响），CPU 只能
做到约 95 条/秒，一个 epoch 要几十小时；改成离线 f16 后，训练期只做 memmap 读取 + mel 域增强，
GPU 变成瓶颈，一个 epoch 降到约 10 分钟。代价是增强被限制在 mel 域（加噪、时间平滑、增益、
电话带宽、SpecAug），波形级 speed perturb 只保留在 `augment.py` 里备用。

### 2.4 正样本合成（这一部分决定了召回上限）

**edge-tts（主合成）**（[synth_edge.py](../KWS/task/alarm_kws/dataset/synth_edge.py)）

- 训练音色 7 个（含辽宁、陕西口音），评估音色 4 个（含台湾腔），**训练/验收音色互斥**，避免评估乐观偏差。
- 文本模板 4 条：`{kw}`、`{kw}啊`、`快{kw}`、`快来人啊{kw}`。
- 韵律变体：语速 5 档（-20%~+20%）、音高 4 档、音量 3 档，每条文本取 12 个变体（按 md5 稳定选取，可复现）。

**Qwen3-TTS（补充音色/韵律）**（[synth_qwen_tts.py](../KWS/task/alarm_kws/dataset/synth_qwen.py)）

- 5 个中文音色：vivian、serena、uncle_fu、dylan（北京）、eric（四川）。
- 模板 14 条，覆盖独立词、动作上下文、情绪拖音：

```
{word} / {word}！/ {word}啊！/ 他要{word} / 你敢{word} / 快{word} /
警察来了，{word} / 大家快来看，有人{word} / 你再不停手我就要{word} /
{word}啊啊啊 / 你别这样，{word} / 我求求你别{word} /
救命啊，有人打我，{word} / 住手，不要打了，{word}
```

- 产物：`data/tts_qwen/<speaker>/<keyword>_<模板号>.wav` + `manifest.jsonl`（字段 `wav/keyword/text/spk/source/duration`）。
- 长词（`有没有道德`/`叫保安`/`什么素质`）合成最慢，补齐到 90 条/词需要分多轮跑（脚本 `_next_index` 支持续跑，不会覆盖）。

**网络真实片段（影视/短剧）**（[fetch_web.py](../KWS/task/alarm_kws/dataset/fetch_web.py) + [mine_positive.py](../KWS/task/alarm_kws/dataset/mine_positive.py)）

1. `yt-dlp` 用 `ytsearch` 搜索 `"{关键词} 短剧 全集"` 等查询，按时长 60s~1h、标题含汉字过滤；
2. 下载 `bestaudio`，ffmpeg 转 16k 单声道 wav；
3. `faster-whisper small/int8` 转写（带时间戳），文本只保留汉字后做子串匹配；
4. 命中的句子按 `[start-0.3s, end+0.3s]` 切出，0.5~8s 才保留，写到 `data/web/pos/<keyword>/`；
5. 追加 `data/web/manifest_pos.jsonl`，`(video, start, keyword)` 去重。

关键实现细节（Windows 上必须这么做，否则会卡死）：

- 长音频按 **60s 分段**转写，段间重叠 2s，时间戳平移回全局再按 `(start×5, text)` 去重；
- **关闭 VAD**（`--use-vad` 默认关），`beam_size=1`；
- manifest 用 `buffering=1` 行缓冲，进程中断也能保留已切片段。

**当前真实样本实况（诚实记录）**：`manifest_pos.jsonl` 共 53 条记录 / 40 个 wav 文件，只覆盖 8 个词：
救命 15、求求你 10、我要报警 3、打死他 3、别打了 3、你服不服 2、叫保安 2、打死你 2。
剩下 10 个词（弄死你、打架了、别打我、往死里打、打不死你、谁来救救我、你去死、凶什么凶、什么素质、
有没有道德）**真实样本仍为 0**，只能靠 TTS 覆盖。原因是影视音轨里这些词的出现密度远低于"救命"，
每部剧命中 0~5 条，长剧集也榨不出多少。

### 2.5 补充正样本如何并入训练

`build_extra_positives.py` 把 Qwen manifest + 网络 manifest 统一成
`data/work/tts_extra_train.jsonl`（字段 `wav/voice/units/keyword/text`，丢掉单元数 <4 的条目），
`build_features.py --split extra_pos` 生成独立特征包。

`train_ctc.py` 在 `_apply_loader` 里检测到 `features/extra_pos/index.jsonl` 存在时，
用 `ConcatDataset` 与 train 合并，并合并 `durations` 给桶采样器，日志会打印：

```
[data] 并入补充正样本 1524 条
```

这样补充正样本**不需要重建 334h 主特征包**，可以增量迭代。

> 重要结论：用 1524 条补充正样本训练出的 v3 **召回反而下降**（0.935 → 0.868），
> dev CTC 却更好（0.4254 → 0.4173）。详见 7.3.1。目前建议：要么不加，要么把补充样本比例
> 压到 1%~5% 以内重试，并用召回而不是 dev loss 验收。

### 2.6 数据层面的已知结论（避免重复踩坑）

| 尝试 | 结果 |
|---|---|
| AISHELL-1/3 全文检索 18 词 | 0 命中（朗读语料不含这类口语喊叫），不能作为真实正样本来源 |
| YouTube 自动字幕挖片段 | 需登录 cookies，且大量短剧无中文自动字幕；`zh-HK` 覆盖率也不稳定 |
| `yt-dlp --cookies-from-browser` | Windows 上 chromium 系会被浏览器锁住数据库，报 `Could not copy Chrome cookie database`；且读取浏览器 Cookie 属于敏感凭证操作，不建议在自动化里做 |
| B 站 yt-dlp | 报 `KeyError('bvid')`，放弃 |
| 无 cookie 直接下载 YouTube 音频/元数据 | 实测正常（yt-dlp 2026.12.12），仅缺少 JS runtime 时个别格式缺失，不影响音轨 |

---

## 3. 标签体系与词表

- 单元 = 声母（21 个）+ 韵母×声调（1~5）。带调韵母形如 `iu4`、`ing4`、`a5`。
- CTC blank 固定为 id 0；词表按训练文本频次 `min_count=50` 过滤。
- **强制保留 18 个关键词用到的所有单元**（`build_vocab(extra_units=...)`），否则解码时会遇到未知单元。
- 当前词表 **154 个单元**（`data/work/vocab.json`）。
- 非汉字、标点、空白直接跳过；数字/英文目前不处理（关键词里没有）。

`units_to_ids` 遇到词表外单元默认丢弃，因此关键词的 ids 长度可能小于单元数；
训练脚本要求一条样本 ids ≥ 4，过短的样本被过滤。

---

## 4. 模型结构

### 4.1 主模型 CTCNet

代码：[model.py](../KWS/net/ctc/model.py)

```
输入 mel [B, T, 40]  (T 为 10ms 帧)
  │ unsqueeze → [B, 1, T, 40]
  ▼
conv1: Conv2d(1→C, 3×3, stride=(1,1)) + BN + ReLU        # T×40
conv2: Conv2d(C→C, 3×3, stride=(1,2)) + BN + ReLU        # T×20
conv3: Conv2d(C→C, 3×3, stride=(1,2)) + BN + ReLU        # T×10
conv4: Conv2d(C→C, 3×3, stride=(2,1)) + BN + ReLU        # T/2×10
  │ permute → [B, T/2, C, 10] → flatten → [B, T/2, C*10]
  ▼
GRU(input=C*10=480, hidden=H, layers=2, batch_first, dropout=0.15, 单向)
  ▼
Dropout(0.15) → Linear(H → 154 单元 logits)
```

- 频率方向总下采样 4 倍（40→10），时间方向下采样 2 倍：**输出帧率 = 50 帧/秒**。
- `logits_lengths(mel_lengths) = (mel_lengths-1)//2 + 1`，与实测一致（400 帧输入 → 200 帧输出）。
- GRU 用 `@torch.cuda.amp.custom_fwd(cast_inputs=torch.float32)` 强制 fp32：宽 GRU 在 fp16 下
  长程依赖会退化，这是实测出来的，不是保险起见。

### 4.2 模型变体与参数量

| 变体 | conv_channels | GRU hidden | 参数量 | 状态 |
|---|---:|---:|---:|---|
| small | 48 | 192×2 | 703.5 K | ✅ 基线/可部署 |
| small_cdc | 48 | 192×2 | 777.6 K | 🧪 对照（卷积后辅助 CTC 头，见 14.4） |
| small_rnnt | 48 | 192×2 | 791.2 K | 🧪 对照（+Transducer 分支，见 14.6） |
| mid | 48 | 384×2 | 2.007 M | ✅ 可训练，指标略好 |
| big | 96 | 512×2 | 4.17 M | ❌ 不收敛 |
| large | 48 | 640×2 | 4.78 M | ❌ 不收敛 |

"不收敛"的表现：ep0 dev CTC 就在 4.18~4.83（small/mid 是 0.9 → 0.3 量级），逐词召回全 0。
排查过学习率（含更低 lr）、batch、`max_frames`、fp16/bf16/fp32、梯度裁剪、数据管线，
并用 8 句小数据做过拟合测试（loss 能降到 1.09，说明实现本身没错）。
结论：**本机 4GB 显存 + cuDNN 在 GRU hidden > 512 时的宽 kernel 组合下达不到可训练状态**，
不是超参问题。4M 以上容量上限暂时不追。

### 4.3 流式推理

`StreamingCTC`（[model.py](../KWS/net/ctc/model.py)）做块级推理：

- 每 `chunk_frames=200`（2 秒）前向一次，**跨块携带 GRU 隐状态**；
- 卷积在块边界用 padding 近似（误差 <2 帧），盒端 C 实现可以缓存卷积尾帧做精确对齐，接口不变；
- `flush()` 处理最后不足一块的帧（<4 帧直接丢弃）。

---

## 5. 训练

### 5.1 超参（`config.TRAIN`）

| 项 | 值 | 说明 |
|---|---|---|
| batch_size | 96 | 桶采样后按帧数上限动态截断 |
| max_frames | 36000 | 单批总帧上限，防 4GB 显存 OOM |
| lr | 4e-4 | AdamW |
| weight_decay | 1e-4 | |
| warmup_steps | 800 | 线性 warmup |
| 调度 | cosine → 0.1×lr | 40000 步退火 |
| epochs | 20 | small 约 10.5 分钟/epoch |
| grad_clip | 5.0 | |
| AMP | fp16 + GradScaler | GRU 内部仍 fp32 |
| num_workers | 6 | prefetch 4 |
| seed | 2026 | |

### 5.2 损失与长度

标准 CTC：`blank=0`、`zero_infinity=True`。输出帧数用 `model.logits_lengths()` 计算；
OOM 时跳过该批并打印 `[oom]`，不中断训练。

### 5.3 采样：按长度分桶

`BucketSampler` 先按时长排序，再切成 `bucket_scale(20) × batch_size` 的大桶，桶内打乱，
逐个出 batch；累计帧数达到 `max_frames` 就提前切批。好处：

- 同 batch 内长度接近，padding 浪费小，GPU 利用率高；
- 长音频不会把一批撑爆显存。

### 5.4 增强（全部在 mel 域，训练期在线做）

`dataset.augment_mel`：

| 增强 | 概率/范围 | 实现 |
|---|---|---|
| 加噪 | 60%，SNR 0~20dB | 从 `noise_mels.npy` 随机取一段，用 `logaddexp(mel, noise+gain)` 在功率谱域正确混合 |
| 混响近似 | 25% | 时间维 avg_pool1d(k=3)，`0.7·x + 0.3·smooth` |
| 电话带宽 | 10% | 首尾各 4 个 mel 通道 -2.0（粗略模拟窄带） |
| 随机增益 | 100% | -8 ~ +6 dB |
| SpecAug | 训练期固定 | 频域 2 个 mask（宽 ≤6）、时域 2 个 mask（宽 ≤10），置 0 |

注意顺序：先 `augment_mel`，再 `normalize`（CMVN），最后 `spec_augment`。
CMVN 用 train 全局统计，验证/评估同一套。

### 5.5 训练循环要点

- 每个 epoch 结束在 dev 上算 CTC loss，**只保存 dev_loss 更低的 ckpt**；
- ckpt 同时保存 `model/optimizer/epoch/global_step/best_loss/arch/vocab_size`，`--resume` 可续训；
- 日志每 100 步打印 running loss 与当前 lr，每 epoch 打印耗时；
- 大模型变体会自动切换 `ARCH_TRAIN` 里的 batch/max_frames（big 用 40/16000）。

### 5.6 当前训练结果

| 实验 | 配置 | dev CTC | 备注 |
|---|---|---|---|
| small base | AISHELL + edge-tts | **0.4254** | 基线，备份 `run/ctc_small_base425.pt` |
| mid | 同上 | **0.3055** | 19 epoch，约 9.5 分钟/epoch |
| small v3 | base + 1524 条补充正样本 | 0.4173 | 20 epoch；**召回反而降到 0.868**，见 7.3 |
| big/large | 4.17M / 4.78M | 4.18~4.83 | 不收敛，已放弃 |

> 注意：`run/ctc_small.pt` 曾被一次错误评估覆盖写坏（dev 36.17）；v3 训练后它又指向
> v3（dev 0.4173，召回 0.868）。**做基线对比/部署请用 `run/ctc_small_base425.pt`**。

v3 的 dev loss 虽然更好（0.4254 → 0.4173），但阈值化后的跨音色召回从 0.935 掉到 0.868，
说明"CTC loss 更低"不等于"关键词更可检出"，评估必须以 `runner_ctc_baseline.py` 的召回/FA 为准。

---

## 6. 解码：关键词-填充 Viterbi

代码：[decode_keyword.py](../KWS/task/alarm_kws/search/decode_keyword.py)

### 6.1 状态图

关键词单元序列 `k1..kL` 展开成 CTC 状态序列：

```
blank, k1, blank, k2, blank, ..., kL, blank     （共 2L+1 个状态）
```

允许三种转移：停留、前进一格、跳过间隔 blank 的重复单元（`k_i != k_{i-2}` 时）。

### 6.2 置信度归一化（与关键词长度无关）

逐帧取一个基线 `b_t`（默认 `max_u log P(u|t)`，也可用 blank 后验），定义：

```
confidence[t] = ( 到达终止状态的最佳路径得分 - Σ_{i=t-used+1..t} b_i ) / used
```

`used` 是路径实际占用的帧数。除以帧数后，长词和短词落在同一尺度，可以共用一套阈值逻辑；
减去基线让"这段音素比随便猜更可信多少"成为可比较的量。

### 6.3 多关键词并行与峰值抑制

- `KeywordBank` 把一个 batch 的关键词塞进 `token_table[K, S]`，numba 里按 K 循环做串行 Viterbi；
  （numba 0.59 的 `parallel=True` 在这个嵌套状态循环上会给出错误结果，所以保持串行。）
- `pick_peaks`：先按阈值筛，再按置信度降序做"最小间隔 50 帧（0.5s）"抑制，避免同一个词连报。

### 6.4 二阶段校验（可选，未启用）

`stage2.py` 是一个 19 类（18 词 + 非关键词）短窗分类器：

- 输入 1.5s（150 帧）窗口，4 层卷积（stride 2×4）+ 全局平均池化 + 线性；
- 正样本 = TTS 关键词整句窗口，负样本 = 真实语音随机窗口（1:4）；
- 评估入口 `runner_ctc_baseline.py infer` 在 `config/kws_ctc_baseline.yaml` 的 `infer.stage2: true` 后，会对 Viterbi 候选点做窗口打分，只保留分类一致的点。

当前仓库里**没有 `run/stage2_best.pt`**，加 `--stage2` 会自动跳过。注意历史经验：
早期用"贪心解码 + 编辑距离 ≤1"做校验时，真实样本召回被压到 5.8%，所以校验器必须可训练。

---

## 7. 评估口径

代码：[runner_ctc_baseline.py](../KWS/task/alarm_kws/engine/runner_ctc_baseline.py)

### 7.1 远场仿真

正/负样本都在 mel 域做随机仿真，模拟远场拾音：

- 70% 概率加噪，SNR 5~15dB；
- 50% 概率时间平滑（`0.65·x + 0.35·smooth(x)`）；
- 随机增益 ±6dB。

随机种子固定（负样本 2026、正样本 2027），保证各模型对比时输入一致。

### 7.2 阈值标定

对每个关键词，给定整机 FA 目标 `T`（例如 5 次/24h）：

```
每词允许触发次数 budget = T / 18 × (负样本时长 / 24)
阈值 = 负样本峰值排序后第 (budget+1) 大的值 + 1e-6
```

即"在该词的负样本峰值分布上，恰好只允许 budget 个点越过阈值"。然后：

- 逐词召回 = 该词正样本中 `score >= 阈值` 的比例；
- 本词 FA24 = 该词在负样本流上的超阈个数 × 24 / 时长；
- 跨词误触发率 = **其他词**的正样本越过该词阈值的比例（衡量词间混淆，如"打死你/打死他"）；
- 整机 FA24 = 18 个词所有超阈峰值按 **1 秒桶去重**后的个数 × 24 / 时长（同一声响只算一次误唤醒）。

### 7.3 当前结果（`neg_limit 20000 / pos_limit 360 / targets 5`，负样本 9.1h）

| 模型 | 平均召回 | 整机 FA24 | 逐词亮点/短板 |
|---|---:|---:|---|
| small base | **0.935** | 0 | 多数词 1.000；救命 0.690、往死里打 0.692、求求你 0.833 |
| mid | **0.947** | 0 | 求求你 0.722；其余接近满分 |
| small v3（+1524 补充正样本） | **0.868** | 0 | 救命 0.638、弄死你 0.735、往死里打 0.654、打不死你 0.667、求求你 0.500 |

v3 相对基线的变化（同口径、同负样本）：

| 关键词 | base | v3 | 变化 |
|---|---:|---:|---|
| 求求你 | 0.833 | 0.500 | **-0.333** |
| 打不死你 | 1.000 | 0.667 | -0.333 |
| 弄死你 | 1.000 | 0.735 | -0.265 |
| 往死里打 | 0.692 | 0.654 | -0.038 |
| 救命 | 0.690 | 0.638 | -0.052 |
| 打架了 | 1.000 | 0.905 | -0.095 |
| 其余 11 词 | 1.000 | 1.000 | 0 |

#### 7.3.1 真实网络片段的交叉验证（不是 TTS 评估集）

为排除"只是 TTS 评估音色不匹配"，用 65 条真实影视/短剧片段（`data/web/manifest_pos.jsonl`）
对三个 ckpt 做同音频对比，指标是关键词-填充置信度的片段最大值均值（越高越好）：

| 关键词 | base425 | v3 | mid |
|---|---:|---:|---:|
| 救命 | -0.465 | **-0.407** | -0.308 |
| 打死你 | -0.600 | -0.551 | -0.527 |
| 我要报警 | -0.332 | -0.614 | -0.353 |
| 打死他 | -0.428 | -0.722 | -0.522 |
| 别打了 | -0.290 | -0.489 | -0.244 |
| 打不死你 | -0.065 | -0.070 | -0.099 |
| 你服不服 | -0.618 | -0.796 | -0.679 |
| 求求你 | -0.204 | -0.644 | -0.273 |
| 叫保安 | -0.594 | -0.592 | -0.296 |
| **平均** | **-0.392** | **-0.574** | **-0.369** |

结论：v3 在真实片段上同样明显变差（只有"救命"略好），**不是评估集偏差，是补充数据本身带来的回退**。
当时的补充正样本 = Qwen3-TTS 1620 条 + 网络片段 65 条，其中 Qwen 占 96%，
推测是 TTS 音色/韵律单一导致声学模型向 TTS 域偏移，压过了少量真实片段带来的收益。

### 7.4 评估口径的局限（必须知道）

1. **负样本只有 9.1h**：整机 FA24=0 的 95% 置信上界约为 `3/9.1×24 ≈ 7.9 次/24h`（泊松"三次法则"），
   还不能对外宣称"已满足 FA≤1"。要出正式结论必须把 `neg_limit: 0`（522h）跑完。
2. **`--pos-limit 360` 与特征包排序耦合**：`build_features` 的 index 按时长排序，取前 360 条会让
   部分关键词完全进不了评估。当前 3 个长词（谁来救救我/什么素质/有没有道德）召回显示为 `nan`
   就是这个原因，不是模型不会。
3. **评估正样本同源风险**：eval_pos 是 TTS 合成（虽与训练音色互斥），真实远场喊叫的分布仍可能更差；
   需要用网络真实片段（当前 40 个 wav）做补充验收。
4. `eval_hardneg` 目前与 eval_pos 同源，是占位 split，不要当成难负样本指标。

---

## 8. 导出与端侧部署

### 8.1 ONNX

`export_onnx.py` 导出 fp32 ONNX（opset 13，动态 batch/时间轴）：

```
输入  mel:    [batch, frames, 40]
输出  logits: [batch, out_frames, 154]
```

导出后用 onnxruntime CPU 自检一次（`[onnx] 自检通过`）。

### 8.2 int8 权重包

当前环境的 `onnxruntime.quantization` 因 protobuf ABI 问题导入会崩溃，所以 int8 采用
"**逐张量对称量化 + 反量化系数**"的自定义权重包：

- `kws_ctc_int8.bin`：按张量名排序的原始字节；
- `kws_ctc_int8.json`：`{units: 词表, tensors: [{name, shape, dtype, scale, offset}]}`；
- `running_mean/var` 等统计量保持 fp32；权重量化公式 `q = clip(round(w/scale), -127, 127)`，
  `scale = max|w|/127`。

现有产物（small）：

| 文件 | 体积 |
|---|---:|
| `kws_ctc_fp32.onnx` | 1.28 MB（历史导出） |
| `kws_ctc_int8.bin` | 321 KB |
| `kws_ctc_int8.json` | 8.5 KB |

> 703.5K 参数的 small 理论 fp32 体积约 2.8MB、int8 约 0.7MB；上面的文件是早期小规模 ckpt 的产物，
> 换了 ckpt 之后请重新导出并实测。

### 8.3 流式演示

```powershell
$env:PYTHONPATH='d:\learning\audio_sed_detection\train\kws'
& "D:\LenovoSoftstore\Install\anaconda3\python.exe" stream_demo.py `
    --wav test.wav --keyword all --chunk 2.0 --threshold -0.30
```

它做的事情与盒端一致：16k 单声道 → LogMel → CMVN → `StreamingCTC` 2s 分块（携带 GRU 状态）
→ `KeywordBank` 在滚动窗口上打分 → 超阈值打印 `[trigger]`。

### 8.4 盒端 C 实现对齐清单

| 项 | 参数 |
|---|---|
| 采样率 | 16000，单声道，PCM16 |
| 分帧 | win 400（25ms）、hop 160（10ms）、n_fft 512、center=True |
| Mel | 40 bins，f_min 20，f_max 7600，power=2，log(clamp_min 1e-6) |
| CMVN | 用 `data/work/cmvn.npz` 的 mean/std，逐帧归一化 |
| 模型 | conv×4（stride (1,1),(1,2),(1,2),(2,1)，BN 参数融合进卷积更好）→ GRU×2 → Linear |
| 输出帧率 | 输入帧率 / 2（50 帧/秒） |
| GRU 状态 | 跨块保存 `h`（2 层 × hidden），块长 2s |
| 卷积边界 | 缓存上一块尾部 2 帧可精确对齐 padding |
| 解码 | 关键词-填充 Viterbi，状态 2L+1，逐帧常数开销 |
| 阈值 | 每词独立，来自 `runner_ctc_baseline.py infer` 的标定表（small 基线约 -0.20 ~ -0.35） |
| 去重 | 同一关键词 0.5s 内只报一次；整机 1s 桶去重 |

延迟预算（2s 块）：音频延迟 2s + 前向 + Viterbi，实际可通过 1s 块或重叠块降低，代价是误唤醒略升。

---

## 9. 复现步骤（从零到可跑）

### 9.1 准备环境

```powershell
$env:PYTHONPATH='d:\learning\audio_sed_detection\train\kws'
cd d:\learning\audio_sed_detection\train\kws

# 主环境（训练/评估/导出）
& "D:\LenovoSoftstore\Install\anaconda3\python.exe" -c "import torch;print(torch.cuda.is_available())"

# TTS/ASR 环境（Qwen3-TTS、faster-whisper）
& ".\venv_tts\Scripts\python.exe" -c "import faster_whisper, qwen_tts;print('ok')"
```

### 9.2 下载数据

```powershell
& python download_data.py --keys rir,musan,aishell1_train,aishell1_dev,aishell1_test,aishell3
& python download_data.py --keys primewords,kespeech
```

下载支持断点续传；KeSpeech 是分卷 tar.gz，脚本用 `_ConcatReader` 流式解压，不二次落盘。

### 9.3 生成词表与 manifest

```powershell
& python prepare_corpus.py --stage all
# 产物: data/work/vocab.json, manifest_train/dev/eval_pos/eval_neg/eval_hardneg.jsonl
```

### 9.4 合成正样本

```powershell
# edge-tts：7 训练音色 + 4 评估音色，每文本 12 韵律变体
& python synth_keyword.py --limit 12

# Qwen3-TTS：5 音色 × 14 模板 × 18 词（CPU 很慢，可分批/断点续跑）
& ".\venv_tts\Scripts\python.exe" .\-m KWS.task.alarm_kws.dataset.synth_qwen --templates 14
```

### 9.5 挖真实正样本（可选）

```powershell
# 1) 下载影视/短剧音轨（每词 3 条）
& python -m KWS.task.alarm_kws.dataset.fetch_web --words all --per-word 3

# 2) ASR 切片（Windows 必须 60s 分段 + 关 VAD + beam=1）
& ".\venv_tts\Scripts\python.exe" -m KWS.task.alarm_kws.dataset.mine_positive `
    --manifest data\web\raw_meta.jsonl --segment-sec 60 --beam-size 1 --threads 4

# 3) 合并 Qwen + 网络片段为补充正样本清单
& python -m KWS.task.alarm_kws.dataset.extra_positives
```

### 9.6 特征包

```powershell
& python -m KWS.task.alarm_kws.dataset.features --split all --noise
# 会构建 train/dev/eval_pos/eval_neg/eval_hardneg/extra_pos + cmvn + noise_mels
```

### 9.7 训练

```powershell
# 统一入口：--task 任务包 / --config YAML / --engine 引擎模块 / --mode train|infer|run
# 训练参数在 kws_ctc_baseline.yaml 的 train 段

# small 基线（arch: small / epochs: 20）
& python -m KWS.train --task=alarm_kws --config=kws_ctc_baseline.yaml --engine=engine.runner_ctc_baseline --mode=train

# 中等模型：把 train 段改成 arch: mid / epochs: 20 后再跑同一条命令
# 续训：train 段设 resume: true
```

日志实时写入 `run\train_<arch>.log` 更方便排查（建议启动时重定向）。

### 9.8 评估

```powershell
# 参数在 kws_ctc_baseline.yaml 的 infer 段
# （ckpt / neg_limit / pos_limit / targets / seed / decoders: [filler, fsd]）
& python -m KWS.train --task=alarm_kws --config=kws_ctc_baseline.yaml --engine=engine.runner_ctc_baseline --mode=infer

# 换量程/换 ckpt：复制一份 YAML 改完再指定（示例用 eval_far_quick.yaml）
& python -c "from KWS.task.alarm_kws.config import load_config; from KWS.task.alarm_kws.engine import RunnerEvalFar; RunnerEvalFar(load_config('eval_far_quick')).run()"
```

### 9.9 导出与流式验证

```powershell
& python -m KWS.export --ckpt run\ctc_small.pt --outdir run\export
& python -m KWS.infer --wav test.wav --keyword all --chunk 2.0 --threshold -0.30
```

---

## 10. 踩坑记录（血泪版）

1. **Windows 上 faster-whisper 处理长音频会卡死**：`vad_filter=True` + 长音频 + beam>1 的组合最糟。
   解决：60s 分段、关 VAD、beam=1、段间重叠 2s、manifest 行缓冲。实测从"跑不动"变为可用。
2. **`--cookies-from-browser` 不要用**：chromium 系数据库被浏览器锁住（`Could not copy Chrome cookie database`），
   而且读取浏览器 Cookie 属于敏感凭证操作。YouTube 音轨/元数据实际上不需要 cookies。
3. **B 站 yt-dlp 报 `KeyError('bvid')`**：解析器与站点改版不兼容，直接放弃。
4. **yt-dlp 无 JS runtime 警告**：只影响个别格式，音频格式 140 正常，可以忽略。
5. **4M+ 模型不收敛**：先别怀疑自己写错，用"8 句过拟合"验证实现（能到 1.09 就说明实现正确），
   再逐个排除 lr/batch/fp16/clip，最后接受硬件/算法组合的容量上限。
6. **`ctc_small.pt` 被写坏**：任何"用错 ckpt 评估"都会静默产生离谱数字（dev 36.17），
   重要基线一定要另存（本项目存为 `ctc_small_base425.pt`）。
7. **`--pos-limit` 与时长排序耦合**：取前 N 条会让部分词完全缺席，召回显示 `nan`。
   要么 `--pos-limit 0`，要么按词分层采样（目前未实现，是待改进项）。
8. **numba `parallel=True` 在 Viterbi 上结果错**：保持串行；单次调用开销远小于 GPU 前向，不必强求并行。
9. **AMP 下 GRU 数值退化**：用 `custom_fwd(cast_inputs=float32)` 把 GRU 前向强制 fp32，
   其余层仍走 fp16，速度影响很小。
10. **Windows 不支持 expandable_segments**：负样本评估每 5 个块手动 `torch.cuda.empty_cache()`，
    否则长跑会 OOM。
11. **OOM 不是崩溃**：训练 `_apply_step` 捕获 OOM 跳批，评估也捕获；4GB 卡上这是常态。
12. **特征包 f16 存储**：写入 float16、读取转 float32，mel 动态范围下误差可接受，换来 50% 磁盘和 IO 节省。
13. **补充正样本可能让指标变差**：v3 把 dev CTC 从 0.4254 做到 0.4173，但跨音色召回从 0.935 掉到 0.868，
    真实片段上同样变差。教训：CTC loss 只反映"标签对齐得更好"，不反映"关键词更突出"；
    加数据必须用召回/FA 验收，且 TTS 补充比例过高会把模型拉向 TTS 域。
14. **epoch 时间异常翻 4 倍**：v3 训练 ep0~10 约 12.6 分钟/epoch，ep11 起连续 9 个 epoch 稳定
    49.5 分钟（正好 4 倍），同进程无报错、无其他训练任务；当时 Qwen 合成与 ASR 挖掘恰好结束，
    怀疑 6.3GB 特征包页缓存被挤出后随机读落盘。经验：训练前预热一次特征包（顺序读一遍），
    避免与大批量 IO 任务并行；看到"稳定 4 倍"先查磁盘/缓存，不要误判为模型容量问题。

---

## 11. 已知局限与下一步

### 11.1 当前方案的局限

- **真实正样本太少**：18 个词里 10 个真实样本为 0，TTS 与真实远场喊叫之间存在域差；
- **评估负样本不足**：9.1h 只能给出很宽的 FA 上界，500h 全量流未跑完；
- **评估正样本覆盖偏斜**：`--pos-limit` 导致 3 个长词缺席；
- **模型容量停在 2M 以内**：mid 比 small 好但差距不大（0.935 → 0.947），再大不收敛；
- **二阶段校验未启用**：词间混淆（如"打死你/打死他"跨词误触发 0.01~0.11）还靠阈值兜底；
- **int8 只有权重级量化**：激活仍是 fp32，端侧加速有限。

### 11.2 建议的优先级

1. **补真实正样本**：继续挖影视/短剧（已扩到 38 部 6.8h），优先给 10 个零样本词找素材；
   或引入带对白的公开剧集音轨（需合规）。
2. **按词分层评估**：修改 `_collect_positive_scores`，每个关键词固定取 N 条，消除 `pos_limit` 偏斜。
3. **跑完 500h 全量 FA**：这是唯一能对外承诺的误唤醒结论；可拆成多机/多夜跑。
4. **训练二阶段分类器**：`stage2.py` 已实现，先解决长词召回被校验器误杀的问题，再上整机。
5. **端侧实测**：用 `stream_demo.py` 在目标盒子上测延迟与 CPU 占用；评估 int8 反量化误差
   （比较 fp32 ONNX 与 int8 权重包的 logits 差异）。
6. **词表外词扩展**：换词只需改 `KEYWORDS` + 重新生成关键词 ids，不需要重训模型（这是本方案最大的工程优势）。

---

## 12. 参数量扩到 5M 的结构升级建议

### 12.1 先明确约束：限制不在"总参数量"，而在"单层 GRU 的宽度"

实测事实：

- `small`（conv48 + GRU192×2，703.5K）可训练，dev 0.4254，平均召回 0.935；
- `mid`（conv48 + GRU384×2，2.007M）可训练，dev 0.3055，平均召回 0.947；
- `big`（conv96 + GRU512×2，4.17M）与 `large`（conv48 + GRU640×2，4.78M）**不收敛**，
  ep0 dev 就停在 4.18~4.83，逐词召回全 0；
- 排查过 lr（含更低 lr）、batch、`max_frames`、fp16/bf16/fp32、梯度裁剪、数据管线，
  并用 8 句小数据做过拟合（loss 能到 1.09，说明实现正确）。

因此 5M 预算的升级方向是**加深、加宽卷积、换掉宽 GRU**，而不是继续加宽单层 GRU。
任何新结构都必须保持三个不变量，否则解码/评估/导出全部要改：

1. 输出 154 类（声韵母单元，blank=0）；
2. 时间下采样固定 2（输出 50 帧/秒），`logits_lengths()` 与 CTC 长度一致；
3. 流式可携带状态（GRU 隐状态 / 卷积感受野 / 注意力块缓存）。

### 12.2 候选结构（按落地顺序，均在 5M 预算内）

#### A. 加深 GRU（首选：改动最小、风险最低）

`conv96 + GRU384×4 + dropout0.2`，实测参数量约 **3.97M**。

- 单层 kernel 宽度 384 已在 `mid` 上验证可收敛（384×2），加深到 4 层不触发宽 kernel 问题；
- 参数量增加主要来自第 2~4 层（每层约 887K），比把 hidden 拉到 640 更安全；
- 代价：每 epoch 约 +30%~50%，建议 `lr 3e-4`、`warmup 1600`、`dropout 0.2`。

```python
MODEL_DEEP = {
    "conv_channels": 96,
    "gru_hidden": 384,
    "gru_layers": 4,
    "time_stride": 2,
    "dropout": 0.20,
}
# train_ctc.py 的 ARCH_TRAIN 需要新增一项，避免 4GB 显存 OOM：
# "deep": {"batch_size": 72, "max_frames": 28000}
```

#### B. LSTM 替换 GRU（同预算更"矮"）

LSTM 每层比 GRU 多一组门参数（4 组 vs 3 组），同 hidden 下参数约 1.33 倍：

| 配置 | 估算参数量 |
|---|---:|
| conv48 + LSTM384×2 | 2.63M |
| conv48 + LSTM384×3 | 3.82M |
| conv48 + LSTM448×3 | 约 5.0M |

KWS/小模型 ASR 文献普遍报告"同参数量下 LSTM 略优于 GRU"，代价是更慢。
**但必须冒烟验证**：cuDNN 的宽 LSTM 很可能复现 GRU 的宽 kernel 问题，先跑 2~3 epoch 看 dev 是否能降到 2.0 以下。

#### C. 双路 / 分组 GRU（绕开宽 kernel 的直接办法）

把 hidden 拆成两路并行 GRU 再 concat，单路宽度保持在已验证区间：

- `2 × GRU384×2` + conv96 + fc(768→154)：约 **4.1M**，每路 kernel 宽度 384；
- 想更接近 5M 可以把 conv 加到 128 通道，或每路 416。

```python
class DualGRU(nn.Module):
    def __init__(self, in_dim, hidden, layers):
        super().__init__()
        self.left = nn.GRU(in_dim, hidden, layers, batch_first=True)
        self.right = nn.GRU(in_dim, hidden, layers, batch_first=True)

    def forward(self, x, state=None):
        # state 拆成 (h_left, h_right)，流式时分别透传
        left, right = self.left(x), self.right(x)
        return torch.cat([left[0], right[0]], dim=-1), (left[1], right[1])
```

#### D. 全卷积 TCN / QuartzNet 风格（最容易做流式）

depthwise-separable 1D 卷积堆叠，dilation 1/2/4/8，无 RNN：

- 通道 448、8 块 depthwise-separable（k=5）+ 输入投影 + 线性头 ≈ **3.4M**；
- 通道 512、10 块 ≈ **5.3M**（典型 5M 档）；
- 流式只需缓存卷积感受野（几十帧），**不需要跨块隐状态**，端侧实现比 GRU 简单；
- 风险：CTC 收敛通常需要更长训练（30+ epoch）与更强正则，远场鲁棒性要实测。

#### E. Conformer-lite（长上下文最强，复杂度最高）

4 层、d_model 192、4 heads、FFN 768、depthwise conv k=15，块状注意力（左上下文 1.6s，Emformer 风格）：

- 参数量约 **4.2M**；
- 对"拖音、语速变化、整句上下文"建模最好，理论上最有可能突破 TTS→真实远场的域差；
- 4GB 显存下需要减 batch（32~48）或梯度检查点，训练时间约为 GRU 方案的 2 倍；
- 流式必须做块状/分块注意力，否则延迟不可接受。

#### F. BC-ResNet 编码器 + CTC 头（KWS 专用结构）

Broadcasted Residual Learning 是 Google Speech Commands 上小参数 SOTA 的结构（BC-ResNet 系列）：

- 用频率下采样 + 广播残差块做编码器（2~3M），最后一层换成帧级线性 + CTC；
- 优点：参数效率高、对关键词这类短时模式友好；
- 风险：原结构是"整段分类"，改成帧级 CTC 后需要重新验证收敛与帧率对齐。

#### G. 不增加部署参数的方案：蒸馏

5M 学生 + 更大教师（mid，或服务端 `faster-whisper small`）在无标注真实语音上做软标签蒸馏：

- 部署模型仍是 5M 以内，但能吃到教师对真实远场语音的"知识"；
- 对当前 10 个零真实样本的词，**合成数据 + 蒸馏的收益大概率大于单纯加参数**。

### 12.3 对比与取舍

| 方案 | 约参数 | 流式友好度 | 预期收益 | 主要风险 |
|---|---:|---|---|---|
| A 深 GRU 384×4 | 3.97M | 高（延迟 +2 层） | 中高 | 训练变慢，需重调 lr/warmup |
| B LSTM 384×3 | 3.82M | 高 | 中 | 宽 LSTM 可能同样不收敛，须冒烟 |
| C 双路 GRU 384×2×2 | 4.1M | 高 | 中高 | 实现/流式状态稍复杂 |
| D TCN 512×10 | 5.3M | 最高（无状态） | 中 | 收敛慢，远场鲁棒性待测 |
| E Conformer-lite | 4.2M | 中（需块注意力） | 高 | 显存/实现复杂度最高 |
| F BC-ResNet + CTC | 2~3M | 高 | 中高 | 分类转帧级需验证 |
| G 蒸馏（5M 学生） | 学生 ≤5M | 不变 | 高 | 需教师推理与无标注真实语音 |

一句话取舍：**要稳妥先做 A；想绕开宽 kernel 做 C；要流式最简单做 D；要上限做 E；要性价比做 G。**

### 12.4 大模型配套的超参调整

容量上去后，原超参直接套用往往欠拟合或过拟合，建议同步调整：

| 项 | 原值 | 5M 建议 |
|---|---|---|
| lr | 4e-4 | 3e-4 |
| warmup_steps | 800 | 1600 |
| dropout | 0.15 | 0.20~0.25 |
| SpecAug | 2×2（宽 6/10） | 3×3（宽 8/12） |
| epochs | 20 | 30 |
| batch / max_frames | 96 / 36000 | 按显存减到 72 / 28000 或 64 / 24000 |

### 12.5 验收口径（不许只看 dev loss）

1. **收敛性冒烟**：3 epoch 内 dev CTC 必须降到 2.0 以下（big/large 当年是 4.2+）；
2. **同口径对比**：`config/kws_ctc_baseline.yaml` 的 infer 段用 `neg_limit: 20000 / pos_limit: 360 / targets: [5]`，与 small 0.935 / mid 0.947 对齐；
3. **误唤醒不能变差**：整机 FA24 在 9.1h 上仍为 0，且 500h 全量流上界不劣于 small；
4. **端侧可落地**：导出 ONNX + int8 后，2s 块流式延迟不超过 2.2s，CPU 占用可接受；
5. **保持解码不变**：输出 154 类、50 帧/秒、GRU/卷积状态可跨块传递。

### 12.6 预期收益要冷静

mid 比 small 只高了 1.2 个召回点（0.935→0.947），说明**当前主要瓶颈是数据域差，不是模型容量**。
5M 结构预计再涨 0.5~1.5 个点，且很可能集中在"救命/往死里打/求求你"这类弱词上；
如果目标是真实远场稳定可用，**补真实正样本（尤其 10 个零样本词）比换结构更划算**。

---

## 13. 一页速查

```
数据: 334h 训练 + 522h 负样本 + 1524 条补充正样本
标签: 154 声韵母单元, blank=0
模型: conv×4(时间/2, 频率/4) + GRU 192×2 → 703.5K 参数
训练: AdamW 4e-4, warmup 800, cosine, AMP, 桶采样 96×36000 帧
增强: mel 加噪/平滑/电话带/增益 + SpecAug 2×2
解码: 关键词-填充 Viterbi, 置信度=(score-baseline)/frames, 0.5s 峰值抑制
评估: 每词 FA 预算反推阈值, 整机 1s 桶去重
结果: small 0.935 / mid 0.947 (FA24=5 目标, 9.1h 负样本 FA=0)
      small v3(+1524 补充正样本) 0.868 —— 回退，勿部署（见 7.3.1）
      对比: 同模型换 KWStreamingSearch 的 CTC-FSD 得 0.937（打平）；CDC 融合无增益（见 14 节）
      论文的 Transducer 模型: CTC+RNN-T 融合(冻结主干只训 Transducer) 1.000（见 14.6）
导出: ONNX 动态轴 + int8 权重包(321KB)
流式: 2s 块, 跨块 GRU 状态, 端侧延迟 ≈ 2s
```

---

## 14. 与开源方案 KWStreamingSearch 的对比实验

[X-LANCE/KWStreamingSearch](https://github.com/x-lance/kwstreamingsearch)（Apache-2.0）是
SJTU X-LANCE 三篇 KWS 论文的官方解码实现仓库。本节记录把它接到本项目上做的对比实验。

### 14.1 这个仓库到底提供了什么

| 内容 | 是否提供 |
|---|---|
| CTC 帧同步流式搜索（CTCFsdStreamingSearch） | ✅ 纯解码，输入 logits |
| CDC 跨层一致性融合（cdc_streaming_search.py） | ✅ 解码侧融合，需模型有中间层 logits |
| MFA 多头帧异步 / MFS 帧同步 | ✅ 解码，需多头模型 |
| Transducer / TDT 搜索 | ✅ 解码，需 Transducer 模型 |
| **训练代码、预训练权重、数据** | ❌ 原仓库都没有（本仓库已补齐，见 14.6 / 14.7） |
| 推理依赖 | 仅 torch/numpy，无额外框架 |

所以"训一下"只能有两种正确解读：用它的**解码算法**配我们已训练的模型（实验 A），
或者按它的论文思路改结构重训（实验 B，CDC 需要额外的中间层 CTC 头）。两者都做了。

### 14.2 两套解码算法的实质差异

| | 本项目 keyword-filler | KWStreamingSearch CTC-FSD |
|---|---|---|
| DP 类型 | Viterbi(max) | Viterbi(max) |
| 起始约束 | 序列从首帧起算，起点由 DP 自己选 | **每帧强制重启**（状态 0/1 归零），天然支持流式从头到尾扫描 |
| 归一化 | 减去逐帧最大后验基线（`log_probs.max`），再除以路径帧数 | 加 `HIT_BONUS=3.5` 后除以路径步数，再取 `exp` |
| 输出 | 置信度 ≈ 0 附近（负值为主） | 归一到 (0, 1.2] 之间 |
| 静音剪枝 | 无 | PSD（`exp(p_blank) > 1.0` 才剪枝，默认关闭） |
| 批量能力 | numba 一次算 18 词 | 原实现 B=1、单关键词、纯 Python 循环 |
| 盒端实现 | 状态数 2L+1，逐帧常数 | 相同状态数，但需额外存 `start/total` 两个跟踪数组 |

结论：**两者是同一类算法**（CTC 前缀 Viterbi + 长度归一），差别在"是否逐帧重启"和"是否扣基线"。

### 14.3 实验 A：同模型换解码器（受控对比）

设置：`ctc_small_base425.pt`（703K，dev 0.4254），负样本 20000 条 = 9.1 小时，
正样本 360 条，远场仿真与阈值标定流程完全一致。为提速把 CTC-FSD 用 numba 批量重写
（[kws_stream_search.py](../KWS/task/alarm_kws/search/kws_stream_search.py)，语义逐行对齐原实现，仅省略永不触发的 PSD）。

| 解码器 | 平均召回（FA24≤1） | 平均召回（FA24≤5） | 平均召回（FA24≤10） | 整机 FA24 |
|---|---:|---:|---:|---:|
| keyword-filler（本项目） | 0.935 | 0.935 | 0.935 | 0 |
| CTC-FSD（X-LANCE） | **0.937** | **0.937** | **0.937** | 0 |

逐词差异（FA24≤5）：

| 关键词 | filler | CTC-FSD | 说明 |
|---|---:|---:|---|
| 救命 | 0.690 | **0.966** | FSD 逐帧重启，长词/远场起始边界更宽容 |
| 往死里打 | 0.692 | **1.000** | 同上 |
| 求求你 | 0.833 | **1.000** | 叠词重复发音，FSD 的 token 自环更稳 |
| 我要报警 | 1.000 | 0.900 | FSD 略差 |
| 别打了 | 1.000 | 0.571 | FSD 明显差（短词边界敏感） |
| 叫保安 | 1.000 | 0.829 | FSD 略差 |
| 弄死你 / 打架了 / 打不死你 等 11 词 | 0.853~1.000 | 0.853~1.000 | 基本一致 |

**结论：整体打平（+0.2 个百分点），不是"谁明显更好"，而是各有擅长的词。**
差异来源是归一化方式：扣基线的 filler 对短词更稳，逐帧重启的 FSD 对长词/重复音节更稳。

### 14.4 实验 B：按 CDC 论文思路加中间层 CTC 头再训练

CDC（Cross-layer Discrimination Consistency）的完整流程是"中间层 CTC + 最终层 CTC 双流打分 + 余弦一致性融合"。
仓库只给了融合（且 `fusion_strategy.py` 的 `cdc_vanilla` 有个明显 bug：`return scores` 写在 for 循环里，
只会返回第 1 帧；`KWSBaseSearch.postprocessing` 还引用了未定义的 `self.device`），
训练侧要自己补中间层，所以做了如下近似复现：

| 项 | 设置 |
|---|---|
| 结构 | `small`(703.5K) + 卷积后辅助 CTC 头，共 **777.6K** |
| 损失 | `CTC_final + 0.3 × CTC_aux`（`kws_ctc_cdc.yaml` 的 `train.aux_weight`） |
| 初始化 | 从 `ctc_small_base425.pt` 热启动（`--init`，允许结构差异） |
| 数据 | **不含** `extra_pos` 补充正样本（`--no-extra`），避免与 v3 的数据回退混淆 |
| 计划 | 4 epoch；实际 1 个完整 epoch 后单 epoch 耗时从 10.3 分钟恶化到 35.6 分钟，截断 |

dev CTC：0.4254（基线）→ **0.4718**（ep0）→ 0.4792（ep1，未改善）。同模型三种解码器、9.1 小时负样本：

| 解码器 | 平均召回（FA24≤5） |
|---|---:|
| keyword-filler（本项目） | **0.868** |
| CTC-FSD（X-LANCE） | 0.624 |
| CDC 融合（X-LANCE） | 0.624（与 CTC-FSD 逐词完全一致） |

两个关键观察：

1. **融合项退化**：实测两流激活的余弦一致性 `cos = 0.070 ± 0.022`（几乎恒定），
   而两流逐帧分数的 Pearson 相关系数 `r = 1.0000`。代入 `fused = (ctc + cos)/2`，
   等价于给最终流加一个常数再除以 2，**排序完全不变**，所以 CDC 结果与纯 FSD 一模一样
   （阈值整体从 0.97 平移到 0.48 即是证据）。
   原因是辅助头挂在**共享的卷积特征**上，与最终流高度同源；论文里中间层是独立的编码层，
   异质性更强。换言之：**没有异质性的双流，融合不可能带来增益**。
2. **FSD 对后验锐度更敏感**：同一个模型上 filler 0.868、FSD 只有 0.624。
   FSD 用 `exp(平均对数概率)`，不扣逐帧基线；一旦最终头变"尖锐"（本实验 dev 变差、
   后验分布更集中），大量帧的路径分数被 blank 主导，阈值标定区间被压缩，召回断崖式下降。
   filler 扣掉 `log_probs.max` 后对锐度不敏感，这也解释了实验 A 里两者为何接近、本实验为何分化。

### 14.5 对本项目的结论

- **不迁移解码器**：同模型下两者打平（0.935 vs 0.937），迁移成本（盒端 C 实现、批量评测、
  两套阈值口径）换不到收益。
- **不迁移 CDC**：融合退化为常数平移，且辅助头训练让最终头变差，dev 与召回双降。
- **论文里的 Transducer 模型（CTC+RNN-T）值得迁移**：见 14.6，冻结 CTC 主干只训
  Transducer 分支后，两流等权融合把召回从 0.935 提到 1.000（同为 9.1h 负样本、0 FA 工作点），
  代价是模型 +87.7K 参数与一次 RNNT 解码。
- **值得借鉴的两点**：
  1. 逐帧重启对长词/叠词更友好（救命 0.690→0.966、往死里打 0.692→1.000、求求你 0.833→1.000），
     可以在现有 filler 上加一个"滑动窗口重启"变体，针对性补这三个词的短板；
  2. 他们不扣基线的归一化在模型锐度变化时会塌，反过来证明本项目"逐帧最大后验基线"这一步是必要的，
     换模型/换量化方案时必须保留。
- **复现命令**：

```powershell
$env:PYTHONPATH='d:\learning\audio_sed_detection\train\kws'
# 统一入口：--task / --config / --engine / --mode；一个模型一个 YAML，train 段与 infer 段同文件

# 实验 A：CTC 基线，同模型换解码器（kws_ctc_baseline.yaml 的 infer.decoders: [filler, fsd]）
python -m KWS.train --task=alarm_kws --config=kws_ctc_baseline.yaml --engine=engine.runner_ctc_baseline --mode=infer

# 实验 B：CDC（kws_ctc_cdc.yaml 的 train 段：
#         arch: small_cdc / aux_weight: 0.3 / init: run/ctc_small_base425.pt / epochs: 4 / no_extra: true）
python -m KWS.train --task=alarm_kws --config=kws_ctc_cdc.yaml --engine=engine.runner_ctc_cdc --mode=train
python -m KWS.train --task=alarm_kws --config=kws_ctc_cdc.yaml --engine=engine.runner_ctc_cdc --mode=infer

# 实验 C：论文的 Transducer 模型（CTC+RNN-T），见 14.6（kws_rnnt_mfs.yaml 的 train 段：
#         arch: small_rnnt_frozen / rnnt_weight: 0.3 / freeze_encoder: true /
#         init: run/ctc_small_base425.pt / limit_utts: 40000 / epochs: 2 / lr: 1e-3）
python -m KWS.train --task=alarm_kws --config=kws_rnnt_mfs.yaml --engine=engine.runner_rnnt_mfs --mode=train
python -m KWS.train --task=alarm_kws --config=kws_rnnt_mfs.yaml --engine=engine.runner_rnnt_mfs --mode=infer
```

产物：`run\ctc_small_base425_infer.json`（两解码器召回）、`run\cdc_cmp_ctc_small_cdc.json`、
`run\ctc_small_rnnt_frozen_infer.json`、`run\ctc_small_cdc.pt`、`run\ctc_small_rnnt_frozen.pt`。

### 14.6 实验 C：论文模型（CTC + RNN-T 联合，MFS 融合）复现

论文（TDT-KWS arXiv:2403.13332 / MFA-KWS arXiv:2412.12635）的声学模型是 **Transducer**：
CTC 编码器 + 预测网络（predictor）+ 联合网络（joint），解码时 CTC 分支与 Transducer 分支
分别打分再融合（`MFSStreamingSearch`）。仓库只给解码，模型结构与训练都要自己补。

复现的关键约定（与论文实现逐项对齐）：

| 项 | 实现 | 文件 |
|---|---|---|
| 编码器 | 复用 `CTCNet` 的 conv+GRU，joint 用 GRU 输出（fc 之前） | `KWS/net/ctc/model.py` |
| 预测网络 | `Embedding(155,64) + GRU(64)`，输入 `[blank, u1..uU]`（U+1 帧） | `KWS/net/ctc/rnnt.py` |
| 联合网络 | `tanh(W_enc·enc + W_pred·pred) → Linear(128,155)`，输出 `[T, U+1, V]` | 同上 |
| Transducer 损失 | `torchaudio.functional.rnnt_loss(blank=0, fused_log_softmax=True)` | `kws_rnnt_mfs.yaml` 的 `train.rnnt_weight` |
| Transducer 解码 | `RNNTStreamingSearch` 的 numba 批量复现 | `KWS/task/alarm_kws/search/trans_search.py` |
| 融合 | `equ-dom`：两流逐帧分数等权平均，融合后再取最大值 | `KWS/task/alarm_kws/engine/runner_rnnt_mfs.py` |

解码器正确性校验：同一份随机后验上，numba 版与仓库原 torch 实现逐帧最大绝对误差 **2.98e-08**
（float32 精度极限），可认为等价复现。

两轮训练（均为 40 000 条等间隔抽样的 45 小时子集、不含 `extra_pos`、2 epoch，避免单 epoch 3 小时的长跑）：

| 编号 | 做法 | 可训参数 | dev CTC | CTC 流 | RNN-T 流 | MFS 融合 |
|---|---|---|---:|---:|---:|---:|
| — | 基线 `ctc_small_base425.pt` | 703.5K | 0.4254（全量 dev） | 0.935 | — | — |
| C1 | 论文默认：`CTC + 0.3×RNN-T` 联合训练，lr 1.5e-4 | 791.2K | 0.5726→0.5308 | 0.887 | 0.840 | 0.993 |
| C2 | 冻结 CTC 主干，只训 Transducer 分支，lr 1e-3 | 87.7K | 0.4311¹ | 0.935 | 0.939 | **1.000** |

> ¹ C1/C2 的 dev 只在 4000 条抽样 dev 上算（两个 epoch 分别是 0.5726 / 0.5308 与 0.4311），
> 与全量 dev 的 0.4254 不可直接比；同一子集上基线是 0.4311。C2 的编码器权重与基线完全相同
> （BN 保持 eval 模式、不更新 running stats），所以它的 CTC 流严格复现基线 0.935。

召回率 = 18 词平均，FA24≤1/5/10 三个预算下数值相同（9.1 小时负样本上都没触发），整机 FA 均为 0。

三个结论：

1. **按论文默认做法（联合训练）会亏**：RNN-T 损失把编码器往"更适合 Transducer"的方向拉，
   703.5K 的 CTC 头在一个 epoch 内 dev 从 0.431 → 0.573（同一 4000 条子集），召回 0.935 → 0.887。
   小数据（45 小时子集）下不值得让共享编码器为两个目标妥协。
2. **冻结主干只训 Transducer 分支是划算的**：+87.7K 参数、一 epoch 7 分钟，RNN-T 流单独就有
   0.939（与 CTC 打平），融合后 18 个词全部 1.000，**比基线高 6.5 个百分点**。
3. **增益来自两流的互补性，正好解释了 14.4 为什么 CDC 失败**：

| 关键词 | CTC 流 | RNN-T 流 | 融合 |
|---|---:|---:|---:|
| 救命 | 0.690 | **0.983** | 1.000 |
| 往死里打 | 0.692 | **1.000** | 1.000 |
| 弄死你 | 0.853 | **1.000** | 1.000 |
| 求求你 | 0.833 | **0.944** | 1.000 |
| 我要报警 | 1.000 | 0.900 | 1.000 |
| 打架了 | 0.952 | 0.690 | 1.000 |
| 别打了 | 1.000 | 0.571 | 1.000 |

   两流各自的短板几乎不重合（CTC 弱在"救命/往死里打/求求你"，RNN-T 弱在"打架了/别打了"），
   等权平均即可互补；而 CDC 的两个流挂在同一组卷积特征上，`r = 1.0000`，融合必然退化为常数平移。
   **结论：融合要有增益，前提是两流"足够异质"，不是融合公式本身。**

必须说清的三条局限：

- **FA 分辨率不足**：9.1 小时负样本上三个流都是 0 次触发（95% 置信上界约 7.9 次/24h），
  而融合的阈值更"松"——把预算放到 FA24≤240（约 10 次/小时，不可用但可比）时，CTC 流在
  50 次/24h 就饱和到 1.000，融合要到 81.6 次/24h，RNN-T 流 234 次/24h 也只有 0.993。
  也就是说：**"0 FA 下 1.000"这个点必须在 24 小时以上、按小时计的负样本上再验一次**，
  现在只能说明"同等可测工作点上不比基线差"。
- **跨词误触发变高**：融合阈值下，其他关键词的正样本也会有 2%~23% 越阈（CTC 流是 0~10%）。
  本机 18 词共用一路报警，问题不大；若要逐词区分（比如不同词触发不同动作）不能直接沿用。
- **数据规模**：只有 45 小时子集、2 个 epoch、87.7K 的 Transducer 分支，论文是上千小时。
  继续加数据/加 epoch 大概率还能涨，但本机 4GB 显存 + 单 epoch 3 小时（全量）是硬约束。

### 14.7 解码器移植入库（`search/kwstream/`）

原仓库只有解码、且是逐帧 Python 循环（B=1、单关键词），既不便复用也不便对比。
现已按本仓库风格整包移植到 [search/kwstream/](../KWS/task/alarm_kws/search/kwstream/)，
训练侧由 14.6 的 `RNNTHead` + `RunnerCtcBaseline` 的损失开关补齐，形成"能训练 → 能解码"的闭环。

| 文件 | 内容 | 对应原文件 |
|---|---|---|
| `base.py` | `KWSBaseSearch`：+bonus → 超时置零 → 步数归一 → exp | `base_search.py` |
| `ctc.py` | `CTCFsdStreamingSearch` / `CTCPsdStreamingSearch`（含 PSD） | `CTC/ctc_streaming_search.py` |
| `transducer.py` | `RNNTStreamingSearch` / `TDTStreamingSearch` | `Transducer/trans_streaming_search.py` |
| `fusion.py` | `FusionStrategy`：trans-dom / ctc-dom / equ-dom / cdc-* | `fusion_strategy.py` |
| `cdc.py` | `CDCStreamingSearch`：ICTC + CTC 两层一致性 | `CTC/cdc_streaming_search.py` |
| `mfa.py` | `MFSStreamingSearch`（CTC+RNN-T）/ `MFAStreamingSearch`（CTC+TDT） | `MFA/*.py` |

移植时修掉的 4 处原始 bug（都已写进对应文件注释）：

1. `postprocessing` 用了未定义的 `self.device`，且把分数包成 `torch.Tensor`，
   下游融合再用 `!= PH` 比较张量会直接抛异常 → 统一返回 Python float。
2. `CTCFsdStreamingSearch` 对 `CTCPsdStreamingSearch` 的输出又做了一次 `postprocessing`
   （重复归一化）：首帧只有 1 步可达时分数被放大到 `exp(3.5)≈33`，而正常帧只有 1.2 左右。
   本移植只归一一次，与本项目 numba 版一致。
3. `cdc_vanilla` / `cdc_zero` 的 `return` 写在 for 循环体内，实际只输出第 0 帧 → 改为完整序列。
4. `MFAStreamingSearch` 构造 TDT 搜索时漏传 `durations`、且没调用 `super().__init__` → 补齐。

另外 TDT 需要的逐帧跳帧数 `t2skip`（由 TDT 贪心搜索给出）原仓库未提供，接口保留但本项目未训练 TDT。

对齐校验（[runner_check_kwstream.py](../KWS/task/alarm_kws/engine/runner_check_kwstream.py)）在真实样本上逐帧比对
移植版与 numba 批量版（参数见 `config\kws_kwstream_check.yaml`：ckpt / limit）：

```powershell
python -m KWS.train --task=alarm_kws --config=kws_kwstream_check.yaml --engine=engine.runner_check_kwstream --mode=run
# [救命] frames=62 states=5
#   ctc   max|diff|=5.883e-08  OK
#   rnnt  max|diff|=6.067e-08  OK
#   mfs   max|diff|=5.840e-08  OK
```

CDC 分支用 `run\ctc_small_cdc.pt`（或冒烟 ckpt）验证：`ctc max|diff|=6.5e-08`，
`cdc` 无 numba 参照，只确认能逐帧输出（峰值 1.11 / 均值 0.73）。

训练侧验证（2000 条、1 epoch，仅确认流程通；`ckpt_out` 避免覆盖已有结果；
在 `config\kws_ctc_baseline.yaml` 的 train 段改 `arch / aux_weight / rnnt_weight / init / limit_utts / epochs / ckpt_out` 即可）：

```powershell
python -m KWS.train --task=alarm_kws --config=kws_ctc_baseline.yaml --engine=engine.runner_ctc_baseline --mode=train
# [epoch] 0 dev_loss=0.5288 用时 0.6 分钟（small_cdc + aux_weight 0.3）
# [epoch] 0 dev_loss=0.6813 用时 0.8 分钟（small_rnnt + rnnt_weight 0.3）
```

注意：`kwstream/` 里的实现保留逐帧 Python 循环（便于对齐），只适合小样本冒烟；
全量 9.1 小时评测请用 numba 版 `kws_stream_search.py` / `trans_search.py`（单次评测约 12 分钟）。


---

*文档基于仓库当前实现与实测日志整理（`run/*.log`）。数字会随训练推进变化，引用前请以最新日志为准。*

