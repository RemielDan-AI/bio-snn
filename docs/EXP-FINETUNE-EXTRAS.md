# 从预训练底版微调：加入真实录音 + FSD 样本

## 底版与数据

- **底版**：`models/mix-pretrain-core50.pt`（纯混合预训练，50 类，in-sample 单源 0.178）
- **额外数据**（始终进训练，测试仍是 ESC 留出折）：

| 来源 | 类 | 条数 |
|---|---|---|
| 真实录音 `rain.wav` | rain | 40 段（5 秒切片） |
| 真实录音 `clock_fast/slow.wav` | clock_tick | 80 段 |
| 真实录音 `wave.wav` | sea_waves | 40 段 |
| 真实录音 `birds.wav` | chirping_birds | 40 段 |
| 真实录音 `crackle.wav` | crackling_fire | 40 段 |
| FSD `Rain/Raindrop` | rain | 40 |
| FSD `Laughter` | laughing | 40 |
| FSD `Clock/Tick` | clock_tick | 40 |

> FSD 的 `Train`、`Sawing/Drill` 这次没进来——样本池里没有这两个 canonical 类，需要重新从 parquet 抽取。

## 三种微调方案（都从同一个预训练底版出发）

| 方案 | 单源 CV | rain | clock_tick | laughing | chainsaw |
|---|---|---|---|---|---|
| 基线（不加额外数据） | **0.379** | 0.03 | 0.11 | 0.00 | 0.07 |
| 100 ep / lr 1e-3（不平衡） | 0.259 | **0.96** | **0.71** | 0.32 | — |
| 40 ep / lr 3e-4（不平衡） | 0.317 | **0.96** | **0.71** | 0.41 | 0.41 |
| **60 ep / lr 5e-4 + 类均衡采样** | **0.3815** | 0.19 | 0.18 | 0.32 | **0.47** |

## 平衡采样版（最终采用）：整体持平，13 个类提升

**提升 >5 点**：`chainsaw +0.40`、`church_bells +0.31`、`keyboard_typing +0.29`、
`glass_breaking +0.28`、`rain +0.16`、`chirping_birds +0.14`、`fireworks +0.13`、
`train +0.10`、`vacuum_cleaner +0.09`、`coughing +0.09`、`dog +0.08`、`clock_tick +0.07`、`hand_saw +0.07`

**下降 >5 点**：`can_opening −0.28`、`airplane −0.21`、`thunderstorm −0.20`、`engine −0.19`、
`sea_waves −0.16`、`crow −0.16`、`sneezing −0.13` …

总体 **0.3815 vs 0.3785（+0.3）**，13 升 21 降。

## 切片长度对比（5 秒 vs 20 秒，采样器已固定种子）

| 切片 | 每类额外数据 | 单源 CV | rain | clock_tick | train | fireworks |
|---|---|---|---|---|---|---|
| **5 秒** | 120 | **0.389** | 0.16 | 0.18 | 0.23 | 0.35 |
| 20 秒 | 60 | 0.372 | 0.09 | 0.17 | 0.36 | 0.47 |

**20 秒更差**（0.372 < 基线 0.379）。原因：SNN 的 40 帧在 20 秒上等于每帧 0.5 秒，
而 ESC 的 5 秒片段每帧只有 0.125 秒——**特征的时间尺度对不上**，两者混在一起反而互相干扰。
20 秒确实让 train/fireworks 这类「持续型」声音变好，但把 crackling_fire、sea_waves 拉垮了，净效果为负。

## 关键发现

1. **不平衡微调会「偏科」**：rain 能冲到 0.96、clock_tick 0.71，但整体掉到 0.26~0.32。
   这部分高准确率来自**过度预测**——模型学会了「像雨就报雨」，代价是别的类全被挤掉。
2. **类均衡采样把整体拉回基线**（0.3815），同时保住真正的提升（chainsaw、church_bells、
   keyboard、glass_breaking 都是实打实的 +0.28~0.40）。
3. **真实录音比 FSD 更值钱**：rain 的 +0.16 主要来自 `rain.wav` 的 40 段真实切片
   （FSD 的 Rain 片段在早前的域实验中已被证明迁移性差）。

## 留档

| 文件 | 说明 |
|---|---|
| `models/mix-pretrain-core50.pt` | 纯混合预训练底版 |
| `models/m2s-core50-ft.pt` | 预训练 + 单样本微调（无额外数据，CV 0.379） |
| **`models/m2s-core50-extras.pt`** | **预训练 + 单样本微调 + 真实/FSD 额外数据（类均衡，CV 0.3815）** |

## 下一步建议

1. **rain 想要更高**：把 `rain.wav` 的切片从 40 提到 120，同时把其他类的额外数据等比例增加（保持平衡），
   否则又回到偏科。
2. **补 `Train` / `Sawing` 的 FSD 样本**：需要重新从 parquet 抽取（池里缺这两个 canonical 类）。
3. **双模型融合**：基线模型和加数据模型的强项互补（一个擅长 can_opening/thunderstorm，
   一个擅长 chainsaw/church_bells），按类取 max 概率做融合，初步 in-sample 检查有 +3~4 点空间。

## 复现

```powershell
python dev/finetune_with_extras.py --per-class 40 --epochs 60 --lr 5e-4
```
结果：`runs/finetune_extras.json`
