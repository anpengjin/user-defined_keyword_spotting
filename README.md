# user-defined_keyword_spotting

面向报警盒场景的**用户自定义关键词唤醒（KWS）**：18 个中文关键词的流式检出，
基于"声韵母 CTC + 关键词-填充解码"，换关键词只需改解码配置，不需要重训模型。

完整方案（数据、模型、训练、解码、评估、部署、踩坑）见
[docs/kws_tutorial.md](docs/kws_tutorial.md)。

## 文档

| 文档 | 内容 |
|---|---|
| [docs/kws_tutorial.md](docs/kws_tutorial.md) | 关键词唤醒全流程（数据 / 训练 / 解码 / 评估 / 部署） |
| [docs/tts_usage.md](docs/tts_usage.md) | Qwen3-TTS 权重获取与合成用法 |
| [docs/sed_glass_tutorial.md](docs/sed_glass_tutorial.md) | 玻璃破碎声检测（传统方法） |

## 方案要点

- **标签**：154 个声韵母单元（21 声母 + 韵母×5 声调 + blank），由 pypinyin 自动生成
- **模型**：4 层卷积（频率/4、时间/2）+ 2 层单向 GRU（192）+ 线性层，**703.5K 参数**
- **训练**：AISHELL-1/3（334h）+ edge-tts/Qwen3-TTS 合成正样本 + 网络真实片段，
  AdamW + AMP + 桶采样 + mel 域增强 + SpecAug，单卡 RTX3050 4GB 约 10.5 分钟/epoch
- **解码**：CTC 后验上的关键词-填充 Viterbi，置信度按路径帧数归一化，0.5s 峰值抑制
- **评估**：按整机 FA/24h 预算反推每词阈值，522h 真实语音作误唤醒流
- **部署**：导出 ONNX(fp32) + int8 权重包，2s 分块流式推理，跨块携带 GRU 状态

## 实测结果

| 模型 | 参数量 | dev CTC | 平均召回（FA24=5 目标） | 整机 FA24 |
|---|---:|---:|---:|---:|
| **small（推荐部署）** | 703.5K | 0.4254 | **0.935** | 0（9.1h 负样本） |
| mid | 2.007M | 0.3055 | **0.947** | 0（9.1h 负样本） |
| small v3（+1524 条补充正样本） | 703.5K | 0.4173 | 0.868（回退） | 0（9.1h 负样本） |

`run/ctc_small_base425.pt` 是推荐基线（即上表 small），`run/ctc_small.pt` 是 v3（指标更差，仅留档）。

> v3 实验说明：加入 Qwen3-TTS 1620 条 + 网络真实片段 65 条后，dev CTC 变好但跨音色召回从
> 0.935 掉到 0.868，65 条真实影视片段上的置信度也同步变差（-0.392 → -0.574）。
> 结论：**补充合成正样本比例过高会把模型拉向 TTS 域**，加数据必须用召回/FA 验收。
> 详见教程 7.3.1 与第 10 节踩坑 13/14。

> 说明：整机 FA 结论目前基于 9.1h 负样本子集，95% 置信上界约 7.9 次/24h，
> 尚不能承诺 FA≤1；4M 以上模型在本机 4GB 显存下无法收敛（详见教程第 4 节）。

与开源方案 [KWStreamingSearch](https://github.com/x-lance/kwstreamingsearch)（X-LANCE）的
解码器对比见教程第 14 节：同模型换解码器整体打平（0.935 vs 0.937），各有擅长词。
论文里的 **Transducer 模型（CTC + RNN-T 联合，MFS 融合）** 也已复现（教程 14.6）：
冻结 CTC 主干只训 Transducer 分支后，RNN-T 流单独 0.939、两流等权融合 **1.000**
（9.1h 负样本、同口径 0 FA），且两流的失败词互补；联合训练版本因 CTC 头漂移而变差（0.887）。
它的解码器已整包移植到 `search/kwstream/`（修掉 4 处原始 bug），训练侧由
`RunnerCtcBaseline` 的 `aux_weight`（CDC）/ `rnnt_weight`（RNN-T）开关补齐；
`engine/runner_check_kwstream.py` 在真实样本上逐帧对齐移植版与 numba 版（max|diff| ≈ 6e-08）。

## 目录结构

代码按 AudioEnhancer 风格分层：入口 / 网络 / 任务 / 引擎。

```
KWS/                              主包，命令统一 python -m KWS.xxx
  train.py                        训练入口
  infer.py                        流式推理演示
  export.py                       ONNX + int8 导出
  net/ctc/model.py                CTCNet（含 CDC 辅助头 / Transducer 分支）/ StreamingCTC
  net/ctc/rnnt.py                 RNNTHead（预测网络 + 联合网络）
  task/alarm_kws/
    config/                       __init__.py（路径与超参）+ kws_*.yaml（每个模型一个，含 train/infer 两段）
    label.py                      声韵母单元表
    dataset/                      download / corpus / synth_* / fetch_web / mine_* / features / data / augment
    search/                       decode_keyword / kws_stream_search / trans_search / kwstream / stage2
    engine/                       runner_ctc_baseline / runner_ctc_cdc / runner_rnnt_mfs / runner_check_kwstream
  task/sed/                       玻璃破碎声检测（传统信号处理 + 规则判决，不含任何模型）
    config/                       __init__.py（路径与 YAML 读取）+ kws_glass_detect.yaml（阈值/权重/窗口）
    feature.py                    帧化与逐帧声学特征（分带能量 / 平坦度 / 谱通量 / 质心 / ZCR）
    detector.py                   规则打分 + 因果状态机判决（候选起点 / 窗口证据 / 否决 / 不应期）
    synth.py                      合成玻璃破碎正样本与 6 类负样本（固定种子，可复现）
    engine/runner_glass_detect.py RunnerGlassDetect（合成自检 / 单文件 / 目录批量检测）
docs/kws_tutorial.md              完整教程
docs/tts_usage.md                 Qwen3-TTS 获取与使用
run/                              训练日志、checkpoint、导出产物
```

`data/` 与 `models/` 因体积过大不入库；按教程第 9 节命令可完整复现。

玻璃破碎声检测（sed）的判据、阈值、自检与调参轨迹见
[docs/sed_glass_tutorial.md](docs/sed_glass_tutorial.md)。

TTS 权重（Qwen3-TTS 0.6B / 1.7B）及合成用法见 [docs/tts_usage.md](docs/tts_usage.md)：
两套权重合计约 5.6GB，超过 GitHub 单文件 100MB / Release 2GB / LFS 免费 1GB 的限制，
仓库只保留代码与用法，权重请按文档第 1 节从官方仓库下载。

## 快速开始

```powershell
cd <repo>
$env:PYTHONPATH='<repo>'
python -m KWS.task.alarm_kws.dataset.features --split all --noise
# 训练 / 推理都走统一入口，参数在 config/kws_*.yaml（train 段 / infer 段）
python -m KWS.train --task=alarm_kws --config=kws_ctc_baseline.yaml --engine=engine.runner_ctc_baseline --mode=train
python -m KWS.train --task=alarm_kws --config=kws_ctc_baseline.yaml --engine=engine.runner_ctc_baseline --mode=infer
# 玻璃破碎声检测（sed）：传统信号处理，无模型；eval.wav / eval.wav_dir 留空则跑合成集自检
python -m KWS.train --task=sed --config=kws_glass_detect.yaml --engine=engine.runner_glass_detect --mode=run
python -m KWS.export --ckpt run\ctc_small_base425.pt --outdir run\export_best
python -m KWS.infer --wav test.wav --keyword all --chunk 2.0 --threshold -0.30
```

## 关键词

```
救命 打死你 弄死你 打架了 我要报警 打死他 别打我 别打了 往死里打 打不死你
谁来救救我 你服不服 你去死 求求你 凶什么凶 什么素质 有没有道德 叫保安
```

## 许可

代码随仓库公开；使用的数据与预训练模型遵循其各自许可
（AISHELL、Primewords、KeSpeech、MUSAN、RIRS_NOISES、Qwen3-TTS 等）。
