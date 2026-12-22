# 玻璃破碎声检测（SED 传统方法）实现与调参记录

本文记录报警盒项目里"玻璃破碎声检测"这一路 SED 任务：为什么不做模型、信号怎么流、每项特征管什么、
判决逻辑与阈值怎么定、自检与真实调参轨迹、局限与后续。目标读者是想改阈值、换场景或拿真实数据重标定的人。

- 工程根目录：`kws/`；解释器：`D:\LenovoSoftstore\Install\anaconda3\python.exe`
- 所有命令先设置：`$env:PYTHONPATH='d:\learning\audio_sed_detection\train\kws'`
- 代码纯 `numpy` 实现，**不含任何训练模型/神经网络**，也没有 checkpoint

---

## 1. 任务定义

SED（Sound Event Detection）要回答两件事：**什么声音**在响、**什么时候**响。玻璃破碎是典型"突发型"
事件：一次冲击（attack ≤ 5 ms）→ 宽带高频爆发（4~8 kHz 为主）→ 快速衰减 + 碎片"叮当"多峰。

验收只看三个数：**召回率**（玻璃破碎正样本被判出事件的比例，要求 ≥ 0.90）、**误报率**（负样本被判成
玻璃破碎的比例，要求 ≤ 0.10）、**平均判决延迟**（候选起点到出事件，本实现固定为判决窗长度）。

为什么这里**不用模型**：

| 角度 | 结论 |
|---|---|
| 数据 | 真实玻璃破碎录音稀缺且难标（事件短、有混响、玻璃类型差异大），训练数据只能靠合成，模型易学成"合成器指纹" |
| 可解释 | 安防产品要能解释误报。规则每次都能输出证据向量与否决原因（如 `原因=过快回落(拍手/敲击)`） |
| 算力 | 端侧只有 MCU 级预算，传统特征每帧几次 FFT 量级运算，不需要权重文件与推理框架 |
| 可维护 | 换灵敏度只改 YAML 阈值，不必重训、不必回归整条训练链 |

所以本实现是"**证据链 + 显式否决**"的传统方案，与 TI 应用笔记、老一代玻璃破碎探测器的做法同源（见第 9 节）。

## 2. 算法总览

```
wav (16 kHz 单声道) → 峰值归一化（peak=0.95，使绝对能量门限与录音增益无关）
  → 帧化 win=400 (25 ms) / hop=160 (10 ms) / n_fft=512 (32 Hz/bin)
  → 逐帧特征 band_energy(6 带) / high_ratio / mid_ratio / low_ratio
              flatness(1.5~8 kHz) / flux / centroid / zcr / env_db / rise_db
  → 候选起点 rise_db>8 dB 且 flux>0.15 且 high_ratio>0.25 且 env_db≥-55 dB
  → 起点后累计 600 ms（60 帧）窗口，统计 7 项证据
  → 每项按 YAML 断点分段线性映射到 0~1，加权求和 score；同时数命中判据 hits
  → 4 类显式否决（低频主导 / 过快回落 / 持续噪声 / 单音或语音）→ 直接放过
  → score≥0.60 且 hits≥4 → 事件 {start_ms, end_ms, decide_ms, score, evidence}
  → 不应期 1 s（同一次碎裂只报一个事件）
```

对应代码：帧化与特征在 [feature.py](../KWS/task/sed/feature.py)，窗口统计/打分/否决/状态机在
[detector.py](../KWS/task/sed/detector.py)，合成自检集在 [synth.py](../KWS/task/sed/synth.py)，
跑批入口在 [runner_glass_detect.py](../KWS/task/sed/engine/runner_glass_detect.py)，参数在
[kws_glass_detect.yaml](../KWS/task/sed/config/kws_glass_detect.yaml)。

状态机三态：`idle`（找候选起点）→ `window`（攒 600 ms 证据）→ `refractory`（不应期计时，到期回
`idle`）。判决失败的窗口直接回 `idle`，不清帧计数，所以下一个候选起点可以紧接着出现。

## 3. 逐帧特征

25 ms 分析窗、10 ms 帧移：玻璃破碎冲击很短，窗再长会把 attack 糊掉；10 ms 也是状态机的时间分辨率
（600 ms 窗 = 60 帧，1 s 不应期 = 100 帧）。

| 特征 | 定义 | 物理意义 | 典型值区间 |
|---|---|---|---|
| `band_energy` | 6 个分带（0-300 / 300-1k / 1k-2k / 2k-4k / 4k-8k / 8k-16k Hz）功率和 | 能量的频域分布 | 冲击帧高频带占主导，静音帧各带极小 |
| `high_ratio` | 4~16 kHz 能量 / 全带能量 | 玻璃碎裂"沙沙"高频强；人声/关门高频几乎没能量 | 玻璃 0.4~0.7；语音/关门 < 0.2 |
| `mid_ratio` | 2~8 kHz 能量 / 全带能量 | 中高频"脆"的成分，辅助观察 | 冲击帧 0.3~0.8 |
| `low_ratio` | 0~1 kHz 能量 / 全带能量 | 关门/脚步/敲击的低频主导程度（否决证据） | 关门 > 0.55；玻璃 < 0.3 |
| `flatness` | 1.5~8 kHz 内 功率谱几何均值 / 算术均值 | 宽带噪声性：宽带趋近 1，线谱趋近 0 | 玻璃冲击 0.2~0.5；单音/浊音 < 0.1 |
| `flux` | 功率谱按帧总和归一后，相邻帧正增量之和 | 谱突变强度，只有瞬态冲击才高 | 冲击帧 0.3~0.8；稳态 < 0.1 |
| `centroid` | 谱质心 | 亮度：高频事件质心高 | 玻璃 > 2.5 kHz；低频冲击 < 1.5 kHz |
| `zcr` | 窗内符号变化次数 / 窗长 | 过零率，宽带噪声与低频/浊音差异明显 | 宽带 0.1~0.3；浊音 < 0.05 |
| `env_db` | 帧功率和的 dB（3 帧滑动平均） | 能量包络，用于峰值/衰减/时长统计 | 归一化后冲击峰约 -6~-15 dB |
| `rise_db` | `env_db[t] - env_db[t-5]`（50 ms 差分） | 起振陡峭度：玻璃 attack ≤ 5 ms，远超缓起振 | 玻璃 10~30 dB；关门/语音 3~8 dB |

两个实现细节（不改会踩坑）：谱类证据只在"有效能量帧"（`env_db ≥ 峰值 - 20 dB`）上统计——静音/尾巴帧
功率只剩数值底噪、平坦度会虚高到 1，直接取全场最大会把提示音误判成宽带噪声；`decay_ms` 用哨兵值
5000 ms 表示"窗口内始终没回落到 峰值-10 dB"，让"没衰减"能被 `sustained` 否决吃掉。

## 4. 判决逻辑

### 4.1 候选起点（3 条同时满足 + 能量门限）

| 条件 | 门限 | 挡掉什么 |
|---|---|---|
| `rise_db` | > 8 dB / 50 ms | 缓起振的关门、语音、持续噪声（起振阶段就被挡） |
| `flux` | > 0.15 | 稳态噪声、缓慢渐变的音乐 |
| `high_ratio` | > 0.25 | 低频冲击（关门、脚步）、低沉人声 |
| `env_db` | ≥ -55 dB | 静音段的小起伏 |

### 4.2 窗口 7 项证据与分段线性映射

窗口凑满 60 帧后统计 7 项证据，每项用 `maps` 断点做 `np.interp`（超出两端取端点值）映射到 0~1，乘权重求和：

| 证据 | 权重 | 映射断点（证据值 → 得分） | 判据 `hits` |
|---|---:|---|---|
| `flatness_max` | 0.28 | 0.10→0，0.32→1 | ≥ 0.14 |
| `high_ratio_mean` | 0.20 | 0.22→0，0.45→1 | ≥ 0.26 |
| `centroid_mean` | 0.12 | 1800→0，3200→1 | ≥ 1900 Hz |
| `zcr_mean` | 0.08 | 0.05→0，0.16→1 | ≥ 0.06 |
| `flux_peak` | 0.10 | 0.25→0，0.55→1 | ≥ 0.25 |
| `decay_ms` | 0.12 | 95→0，180→1，450→1，800→0 | ∈ [95, 800] ms |
| `duration_ms` | 0.10 | 120→0，300→1，1200→1，1800→0 | ∈ [150, 1500] ms |

### 4.3 两条门限一起用

`score_th = 0.60`（加权总分）与 `min_hits = 4`（7 条判据至少命中 4 条）必须同时成立。两者并存是为了
**防止某一项虚高拉分**：鼓掌的 `high_ratio_mean`/`zcr_mean` 都很高，分数能到 0.87（见 6.2 日志），
但 `decay_ms` 短，过不了否决；反过来某项略低但证据齐备时总分仍能过线。判决 = `score ≥ 0.60` 且
`hits ≥ 4` 且无非决。

### 4.4 四类显式否决（不靠分数兜底）

| 否决 | 触发条件 | 对应现实声音 |
|---|---|---|
| `low_freq` 低频主导 | `low_ratio_mean ≥ 0.55` 且 `high_ratio_mean ≤ 0.30` | 关门、敲击、脚步 |
| `transient` 过快回落 | `decay_ms < 95 ms` | 单次拍手、敲击（高频 95 ms 内就掉 10 dB） |
| `sustained` 持续噪声 | `decay_ms > 1000 ms` 或 `duration_ms > 1500 ms` | 白噪/风机/流水（峰后不衰减） |
| `tonal` 单音或语音 | `flatness_max < 0.13` | 提示音、语音、乐器单音 |

`transient` 与 `sustained` 合起来是一个"衰减时间窗口"：太快 = 拍手，太慢 = 持续噪声，中间段才是玻璃
碎裂（碎片会持续"叮当"上百毫秒）。命中后进入 1000 ms 不应期，一次真实碎裂会激出多个候选起点（主冲击 +
碎片叮当 + 混响），不应期保证只报一个事件。

## 5. 参数表

全部来自 [kws_glass_detect.yaml](../KWS/task/sed/config/kws_glass_detect.yaml)，改完不用动代码：

| 参数 | 值 | 物理含义 |
|---|---|---|
| `high_ratio_th` | 0.25 | 4~8 kHz 能量占比门限：玻璃碎裂高频强，人声/关门达不到 |
| `rise_th` | 8 dB | 50 ms 内的能量涨幅门限：玻璃 attack ≤ 5 ms，缓起振过不去 |
| `flux_th` | 0.15 | 归一化正向谱通量门限：瞬态冲击才有的谱突变 |
| `min_env_db` | -55 dB | 绝对能量门限（归一化后），静音段小起伏不进候选 |
| `window_ms` | 600 ms | 候选起点后累计时长，也是**一次判决的固定延迟** |
| `decay_drop_db` | 10 dB | "峰后衰减用时"的参考落差 |
| `duration_drop_db` | 15 dB | 有效能量持续时长 = 高于 (峰值-15 dB) 的首末帧跨度 |
| `decay_ms_min`（veto.transient） | 95 ms | 低于此值判拍手/敲击（合成玻璃最低 80~90 ms，取 95 ms 是折中） |
| `decay_ms_max`（veto.sustained） | 1000 ms | 高于此值判持续噪声 |
| `duration_ms_max`（veto.sustained） | 1500 ms | 有效能量过长同样判持续噪声 |
| `flatness_min`（veto.tonal） | 0.13 | 平坦度太低 = 稀疏线谱 = 单音/语音 |
| `low_ratio_min` / `high_ratio_max` | 0.55 / 0.30 | `veto.low_freq` 的低频主导区间 |
| `score_th` | 0.60 | 加权总分门限 |
| `min_hits` | 4 | 独立判据命中数下限（共 7 条） |
| 权重 | 平坦度 0.28 / 高频占比 0.20 / 质心 0.12 / ZCR 0.08 / flux 0.10 / 衰减 0.12 / 时长 0.10 | 和为 1.0；平坦度（宽带噪声性）与高频占比是最强证据 |
| `refractory_ms` | 1000 ms | 不应期，同一次碎裂只报一次 |

## 6. 自检结果与调参轨迹

自检集由 [synth.py](../KWS/task/sed/synth.py) 用固定种子（`seed: 20261221`）生成：40 条正样本（冲击 +
高频宽带 + 指数衰减 + 2~5 个碎片叮当 + 随机混响 + 底噪）、8 类负样本各 10 条。**这些是合成数据，不是
真实录音**，结论只用于阈值初标定（见第 7 节）。

| 版本 | 召回 | 误报 | 说明 |
|---|---|---|---|
| 6 类负样本版 | 1.000 (40/40) | 0.000 (0/60) | 只有白噪/粉噪/关门/语音/提示音/和弦，太容易 |
| 加两个硬负样本 | 1.000 (40/40) | 0.125 (10/80) | 加入金属碰撞 + 鼓掌后，**鼓掌 10/10 全部误报** |
| `decay_ms_min=120 ms` | 0.850 (34/40) | 0.000 (0/80) | 拍手压住了，但砍掉 6 条玻璃（合成玻璃衰减偏短） |
| **最终 `decay_ms_min=95 ms`** | **0.925 (37/40)** | **0.013 (1/80)** | 折中点：鼓掌降到 1/10，其余负样本全 0 |

最终版本（`--mode=run` 输出）：白噪/粉噪/关门/语音/提示音/和弦/金属碰撞均 **0/10**，鼓掌 **1/10**；
平均判决延迟 **577 ms**（候选起点 → 出事件，判决窗 600 ms）；验收召回 ≥ 0.90 PASS、误报 ≤ 0.10 PASS。

单文件示例：一条玻璃破碎样本 `score=0.98 decay=280ms`，命中（平坦度、高频占比、质心、ZCR、flux 全在
高位，衰减落在 180~450 ms 满分区间）；一条鼓掌样本 `decay=130ms`，**仍被判为玻璃破碎**——这是唯一剩下
的误报形态（见第 7 节第 2 条）。被拒样本的日志形如
`[负] neg_clap_07 判定=非玻璃破碎 原因=过快回落(拍手/敲击) score=0.87 hits=6`，调参时先看 `原因=`
再决定动哪个阈值：分数已经很高却被否，说明问题在否决条件而不在总分。

## 7. 局限与后续

1. **合成数据非真实录音**：正样本由"冲击 + 高频宽带 + 指数衰减 + 叮当 + 混响"手工拼出，真实玻璃
   （单层/双层/钢化、不同厚度、不同房间混响）的谱形与衰减分布更散，所有阈值必须用真实数据重标定。
2. **拍手与玻璃在 10 dB 衰减时间上重叠**：玻璃 80~390 ms vs 鼓掌 50~100 ms，交界区（90~100 ms）无法
   只靠 `decay_ms` 分开，这也是 `decay_ms_min` 从 120 ms 退到 95 ms 的原因。
3. **600 ms 固定判决延迟**：延迟 = 窗口长度，要压低延迟只能缩短窗口，代价是证据（尤其 `duration_ms`）
   不足、误报上升，属于精度与延迟的硬交换。
4. **需要真实数据集重标定**：MIVIA Audio Events、DCASE 2017 Task 2（含 glass breaking 类）、ESC-50 的
   `glass_breaking` 类都能用；建议顺序：先看 `decay_ms` 分布，再定 `decay_ms_min/max`，最后动
   `score_th` 与权重。
5. **可加"碎片叮当多峰计数"作为第 8 项证据**：窗口内 3~7 kHz 的峰个数是拍手与玻璃最本质的差异
   （拍手单峰、玻璃多峰），优先级高于继续调 `score_th`。

## 8. 复现命令

统一入口，参数全在 YAML 里（在 `kws/` 下执行）：

```powershell
$env:PYTHONPATH='d:\learning\audio_sed_detection\train\kws'
# 合成集自检：逐条判定 + 召回/误报/各类误报/平均判决延迟
python -m KWS.train --task=sed --config=kws_glass_detect.yaml --engine=engine.runner_glass_detect --mode=run
```

`eval` 段决定跑哪种模式：

| YAML | 行为 |
|---|---|
| `eval.wav` 非空 | 只检测这一条 wav（任意采样率，内部重采样到 16 kHz 单声道） |
| `eval.wav_dir` 非空 | 递归检测目录下所有 `*.wav`，逐文件打印事件与汇总命中数 |
| 两者都空 | 跑合成集自检（第 6 节的结果就是这么来的） |

例如把真实录音目录填进 `eval.wav_dir: "D:/data/glass_eval"` 后，仍然用上面那条命令即可。

## 9. 参考文献

**专利与厂商应用笔记（8 条）**

1. **A Simple Glass-Breakage Detector Using an MSP430 MCU（SLAA351A）** — Robin Kammel, Kripasagar Venkat / TI，2007（2018 修订）— <https://www.ti.com/document-viewer/lit/html/SLAA351>
   作用：给出"频段能量组成比 + 峰值计数 + 过零计数"判据链，4~8 kHz 频域组成比直接对应本实现的 `high_ratio`。
2. **US4837558 Glass break detector** — William E. Abel, Douglas H. Marman，1989 — <https://patentimages.storage.googleapis.com/pdfs/US4837558.pdf>
   作用：4~8 kHz 响应峰 + 固定时间窗内判决，对应本实现的 4~8 kHz 分带与 600 ms 窗口。
3. **US5450061 Glass break detection using temporal sequence of selected frequency characteristics** — Richard L. McMaster / Detection Systems, Inc.，1995 — <https://patentimages.storage.googleapis.com/pdfs/US5450061.pdf>
   作用：先低频（glass flex）后高频（冲击 + 碎裂）的时序要求，对应本实现的候选起点 + 窗口序列证据 + `low_freq` 否决。
4. **US5742232 Glass breaking detection device** — Akira Kurahashi, Toshio Hayashi / Nippondenso，1998 — <https://patentimages.storage.googleapis.com/pdfs/US5742232.pdf>
   作用：峰保持 + 平滑比较，要求首波 20~25 ms 内衰减 20 dB，对应本实现的 `decay_ms`。
5. **CN114429769B 玻璃破碎声音侦测方法及相关设备** — 2020 申请 — <https://zhuanli.tianyancha.com/21d3090d156d4a4362e82c839fc8b6a3>
   作用：先判"爆裂音"，再要求峰后 Np 帧能量衰减量落在预设范围，对应本实现的 `decay_ms` 区间判据 + `transient` 否决。
6. **CN205209626U 基于特征音频识别的传感器** — 2015 — <https://www.xjishu.com/zhuanli/52/CN205209626.html>
   作用：单片机 + 数字阈值滤波提取特征频率再比对，是"端侧只用阈值规则"的成本依据，支撑本实现不做模型。
7. **CN202111303058 一种基于频谱分析的车窗远程防盗报警系统及方法** — 2021 申请，2022-02-08 公开 — <https://www.xjishu.com/zhuanli/29/202111303058.html>
   作用：FFT 求中心频点 `fx` 并与"车窗碎裂频率范围"比对，对应本实现的 `centroid` 判据。
8. **EP3665484B1 Acceleration-based window glass break detection** — MOJ.IO Inc.（PCT/CA2018/051017 → WO 2019/068172），2022 授权 — <https://data.epo.org/publication-server/rest/v1.0/publication-dates/20221005/patents/EP3665484NWB1/document.pdf>
   作用：高低两频段各设 PSD 门限，并要求首击后 0.2~0.4 s 出现"破碎后"二次信号，对应本实现的双门限 + 窗口内 `duration_ms` 证据。

**论文（6 条）**

1. **On application of Wavelet Packets Decomposition to glass breaks acoustic signal features extraction** — Ireneusz Bemke, Romuald Zielonko / Gdansk Univ. of Technology，IMEKO TC4，2008 — <https://www.imeko.info/publications/tc4-2008/IMEKO-TC4-2008-085.pdf>
   作用：玻璃破碎专用特征工程（小波包 + 时频特征），并指出误报主要来自"偶然撞击玻璃"，本实现的 `transient` 否决针对同一类硬负样本。
2. **Reliable detection of audio events in highly noisy environments** — P. Foggia, N. Petkov, A. Saggese, N. Strisciuglio, M. Vento，Pattern Recognition Letters 65 (2015) 22-28 — <https://www.cs.rug.nl/~nick/wp-content/uploads/2016/10/PRL-audio-bag-of-words.pdf>
   作用：提出 MIVIA Audio Events（GB/GS/S/BN，每类 6000 事件，SNR 5~30 dB），是真实数据重标定的首选集；其"短事件与长事件都要覆盖"对应本实现的 `duration_ms` 区间。
3. **Audio Surveillance of Roads: A System for Detecting Anomalous Sounds** — 同作者，IEEE T-ITS 17(1)，2016 — <https://research.rug.nl/files/65054140/07321013.pdf>
   作用：两层表示（32 ms 帧级低层特征 + 3 s 窗高层词袋），说明"帧级特征 + 窗口聚合"是异常声检测通用骨架，本实现是其轻量版（25 ms 帧 + 600 ms 窗）。
4. **Sound Event Detection: A Tutorial** — A. Mesaros, T. Heittola, T. Virtanen, M. D. Plumbley，IEEE Signal Processing Magazine 38(5)，2021 — <https://arxiv.org/abs/2107.05463>
   作用：SED 任务定义与评估口径（onset/offset、事件级指标），本实现的事件结构与"召回 + 误报率 + 判决延迟"验收按此框架表述。
5. **ESC: Dataset for Environmental Sound Classification** — Karol J. Piczak / Warsaw Univ. of Technology，ACM Multimedia，2015 — <http://karol.piczak.com/papers/Piczak2015-ESC-Dataset.pdf>
   作用：2000 条 / 50 类环境声数据集（含 `glass_breaking`、`clapping`），baseline 用 MFCC + 过零率，佐证 `zcr` 这类低成本特征的判别力。
6. **Real time end-to-end glass break detection system using LSTM deep recurrent neural network** — W. Y. N. Naing, Z. Z. Htike, A. A. Shafie / IIUM，2019 — <https://pdfs.semanticscholar.org/2f3a/5de2222583f6f1c171093ad5c77a90599e7d.pdf>
   作用：玻璃破碎专用的深度方法（raw wave 端到端 LSTM），出发点是"传统探测器误报多"，是本实现需要持续对表的参照。

**开源实现（3 条）**

1. **van598/glass-breaking-detection** — <https://github.com/van598/glass-breaking-detection>
   作用：玻璃破碎声完整链路（音频特征提取 + 模型 + demo），是"要换成模型时"的起点参考。
2. **dmunkvold/Glass-Break-Detection** — <https://github.com/dmunkvold/Glass-Break-Detection>
   作用：Python 侧玻璃破碎实验代码，也是数据来源的调研入口（指向 MIVIA 玻璃破碎数据）。
3. **reyvaz/Sound-Event-Detection** — <https://reyvaz.github.io/Sound-Event-Detection/>
   作用：以 glass break 为目标的 SED 工程（LSTM + mel，数据由 DCASE 背景 + 事件混成），"事件混背景 + 加混淆事件"的做法与本项目合成自检集一致。

**数据集（3 条）**

1. **MIVIA Audio Events** — University of Salerno（MIVIA Lab）— <https://mivia.unisa.it/datasets/audio-analysis/>
   作用：含 glass breaking 类的公开音频事件集（详见论文第 2 条），是真实数据重标定的第一优先。
2. **ESC-50** — Karol J. Piczak — <https://github.com/karolpiczak/ESC-50>
   作用：50 类各 40 条 5 s 片段，含 `glass_breaking` 与 `clapping`，可快速检验"玻璃 vs 鼓掌"这对硬负样本。
3. **DCASE 2017 Task 2: Detection of rare sound events** — Tampere Univ. of Technology（DCASE 社区）— <https://dcase.community/challenge2017/task-rare-sound-event-detection>
   作用：官方类别含 baby crying / glass breaking / gunshot，用 EBR 控制事件与背景比例合成测试流，与本项目 `synth.py` 的合成方式可直接对齐。
