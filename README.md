# user-defined_keyword_spotting

面向报警盒场景的**用户自定义关键词唤醒（KWS）**：18 个中文关键词的流式检出，
基于"声韵母 CTC + 关键词-填充解码"，换关键词只需改解码配置，不需要重训模型。

完整方案（数据、模型、训练、解码、评估、部署、踩坑）见
[docs/kws_tutorial.md](docs/kws_tutorial.md)。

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
| small | 703.5K | 0.4254 | 0.935 | 0（9.1h 负样本） |
| mid | 2.007M | 0.3055 | 0.947 | 0（9.1h 负样本） |

> 说明：整机 FA 结论目前基于 9.1h 负样本子集，95% 置信上界约 7.9 次/24h，
> 尚不能承诺 FA≤1；4M 以上模型在本机 4GB 显存下无法收敛（详见教程第 4 节）。

## 目录结构

```
src/                 训练与推理全部脚本
  download_data.py       数据集下载（ModelScope）
  prepare_corpus.py      标注解析 -> 拼音单元词表 -> manifest
  synth_keyword.py       edge-tts 多音色正样本合成
  synth_qwen_tts.py      Qwen3-TTS 正样本合成
  fetch_web_audio.py     影视/短剧音轨抓取（yt-dlp）
  mine_web_positive.py   faster-whisper 挖真实关键词片段
  build_extra_positives.py 补充正样本合并
  build_features.py      离线 Log-Mel f16 特征包 + CMVN + 噪声库
  train_ctc.py           流式 CTC 训练
  decode_keyword.py      关键词-填充 Viterbi 解码
  stage2.py              19 类窗口校验网络（可选）
  eval_far.py            召回 + 整机 FA/24h 评估
  export_onnx.py         ONNX + int8 权重包导出
  stream_demo.py         流式推理演示
docs/kws_tutorial.md   完整教程
run/                   训练日志、checkpoint、导出产物
```

`data/` 与 `models/` 因体积过大不入库；按教程第 9 节命令可完整复现。

## 快速开始

```powershell
$env:PYTHONPATH='<repo>/src'
python src\build_features.py --split all --noise
python src\train_ctc.py --arch small --epochs 20
python src\eval_far.py --ckpt run\ctc_small.pt --neg-limit 20000 --pos-limit 360 --targets 5
python src\export_onnx.py --ckpt run\ctc_small.pt --outdir run\export
python src\stream_demo.py --wav test.wav --keyword all --chunk 2.0 --threshold -0.30
```

## 关键词

```
救命 打死你 弄死你 打架了 我要报警 打死他 别打我 别打了 往死里打 打不死你
谁来救救我 你服不服 你去死 求求你 凶什么凶 什么素质 有没有道德 叫保安
```

## 许可

代码随仓库公开；使用的数据与预训练模型遵循其各自许可
（AISHELL、Primewords、KeSpeech、MUSAN、RIRS_NOISES、Qwen3-TTS 等）。
