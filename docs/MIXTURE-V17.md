# v17 混合任务模型：可报多个源（双通道）

## 已固化

| 项 | 内容 |
|---|---|
| 模型 | `models/mixture-v17.pt` |
| 接口 | `dev/mixture_predict.py` 的 `MixturePredictor` |
| 输入 | 2 通道（幅度 + RMS）× 8 带 × 40 帧 |
| 读出 | 多标签 BCE + pos_weight=20，相对阈值 `rel`（默认 0.8） |
| 训练数据 | 2000 干净 + 3933 双源混合 |

## 用法

```python
from mixture_predict import MixturePredictor
mp = MixturePredictor()
mp.predict(mix_wav)          # rel=0.8 → 约 3 个类
mp.predict(mix_wav, rel=0.6) # 更宽 → 约 6 个类，覆盖更高
```

## 官方 5 折成绩

| rel | 平均报几个 | **两源全对** | 至少一个 | F1 |
|---|---|---|---|---|
| **0.8（默认）** | **3.05** | **0.214** | **0.825** | **0.411** |
| 0.7 | 4.44 | 0.320 | 0.900 | 0.379 |
| 0.6 | 6.01 | 0.430 | 0.949 | 0.344 |
| 0.5 | 7.92 | 0.532 | 0.982 | 0.305 |

对比 v16（单通道幅度）：同预算下全对 0.104、至少一个 0.648、F1 0.321。

## 实测（真实 ESC-50 片段混音）

```
dog + rain              → ['rain', 'frog']                                    全对=False
clock_tick + sea_waves  → ['clock_tick', 'sea_waves', 'footsteps',
                           'water_drops', 'pig', 'mouse_click']                全对=True
rooster + crackling_fire→ ['crackling_fire', 'can_opening', 'rooster']         全对=True
```

**狗叫 + 雨声漏了狗叫**——狗叫只有 0.25 秒的瞬态，在 5 秒能量里占比很低；
这正是「能量可加但对瞬态不利」的边界。

## 两个工作点

| 目标 | rel | 报几个 | 全对 | 至少一个 |
|---|---|---|---|---|
| **均衡（默认）** | 0.8 | 3.1 | **0.214** | **0.825** |
| **高召回** | 0.6 | 6.0 | **0.430** | **0.949** |

## 复现

```powershell
python dev/archive_mixture_v17.py   # 训练存档
python dev/mixture_predict.py       # 推理示例
```
