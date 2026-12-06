# 现在能输出多标签吗？能，但只有混合模型，而且能力有限

## 一句话回答

| 模型 | 输出类型 | 能否多标签 |
|---|---|---|
| **stream-hybrid-v19（默认流式）** | softmax 50 类 | ❌ **单标签**（互斥） |
| **mixture-v18（混合任务）** | 50 个独立 sigmoid | ✅ **可多标签** |

**默认的流式模型不能多标签；多标签要靠另一个模型。**

## 混合模型的实际表现（`mixture-v18`，8 带表示）

### 单源输入（本应只报 1 个）

| 输入 | rel=0.8 输出 |
|---|---|
| dog | `['dog', 'water_drops', 'sneezing']`（3 个）|
| rain | `['rain', 'brushing_teeth']`（2 个）|
| clock_tick | `['clock_tick']`（1 个）✓ |
| rooster | `['rooster']`（1 个）✓ |
| sea_waves | `['sea_waves', 'rain']`（2 个）|

**单源时会多报**（平均 1.71 个）。

### 双源混合

| 输入 | 输出 | 全对 |
|---|---|---|
| dog+rain | `['rain','frog','crickets','water_drops']` | ❌ |
| clock_tick+sea_waves | `['train','hand_saw','footsteps','clock_tick',...]` | ❌ |
| rooster+crackling_fire | `['rooster','crackling_fire','crow','water_drops']` | ✅ |

### 三源混合（模型只训练过 2 源）

```
dog+rain+clock_tick              → ['footsteps','frog','fireworks',...]   全中=False
rooster+sea_waves+crackling_fire → ['crackling_fire','wind','car_horn',...] 全中=False
```

**三源完全不支持。**

## 调阈值能改善（零成本）

| rel | 单源平均报几个 | 单源命中 | 双源平均报几个 | 双源全对 | 至少一个 |
|---|---|---|---|---|---|
| 0.80 | 1.71 | 7/7 | 4.40 | 2/5 | 5/5 |
| 0.85 | 1.71 | 7/7 | 3.20 | 2/5 | 4/5 |
| **0.90（推荐）** | **1.14** | 7/7 | **2.20** | 2/5 | 4/5 |
| 0.95 | 1.00 | 7/7 | 2.00 | 2/5 | 3/5 |

**rel=0.90：单源基本只报 1 个，双源报 2 个左右、至少命中一个 4/5。**

（样本只有 7 单源 + 5 双源，趋势比绝对值更可信；5 折 CV 的数字是 rel0.8 全对 0.225。）

## 结论

| 问题 | 答案 |
|---|---|
| 默认模型能多标签吗 | **不能**（softmax 单标签） |
| 有没有能多标签的模型 | **有**：`mixture-v18` |
| 它好用吗 | **一般**：单源会多报（调 rel=0.90 可缓解）、双源全对约 0.23、三源不支持 |
| 想要更好的多标签 | 需要**用 1~3 源的混合数据重训一个多标签模型**（当前只训过 2 源） |

## 建议的用法

| 需求 | 用什么 | 参数 |
|---|---|---|
| 单源识别（默认） | `StreamPredictorV19` | — |
| 需要多个候选 | `MixturePredictor` | **rel=0.90** |
| 高召回（宁多勿漏） | `MixturePredictor` | rel=0.80（平均报 4.4 个） |

## 复现

```powershell
python dev/mixture_predict.py          # 默认示例
python dev/exp_overlap_mitigation.py   # 相关对照
```
