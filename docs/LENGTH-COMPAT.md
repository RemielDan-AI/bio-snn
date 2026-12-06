# 长度兼容性：5 秒是原生长度，长音频必须切块

## 结论先说

| 输入长度 | 直接送 `predict()` | 正确用法 |
|---|---|---|
| **= 5 秒** | ✅ 原生，最好 | — |
| < 5 秒 | ⚠️ 能用但更常拒识 | 直接送 |
| **> 5 秒** | ❌ **不可靠** | **必须用 `predict_long()` 切块** |

## 为什么长音频直接送会坏

两分支的时间基准不一致：

| 分支 | 代码 | 长音频时发生什么 |
|---|---|---|
| mel 分支 | `mel = mel[:, :T]`（T=300 帧≈5 秒） | **只看前 5 秒**，后面全丢 |
| SNN 分支 | `seg = len(wav) // 40` | 整段**压缩进 40 帧**，帧长随长度变 |

所以 10 秒音频：mel 看到「前 5 秒」，SNN 看到「整 10 秒」——
两个分支看到不同的东西，置信度掉下来。

## 实测：同内容拼接（前 5 秒 A、后 5 秒 B）

| 输入 | 直接送 | 切块 |
|---|---|---|
| dog \| rain | **unknown（0.31）** | `['dog', 'rain']` ✅ |
| rain \| dog | **unknown（0.43）** | `['rain', 'dog']` ✅ |
| clock_tick \| sea_waves | clock_tick（0.52）✗ 漏后段 | `['clock_tick', 'sea_waves']` ✅ |
| rooster \| crackling_fire | rooster（0.65）✗ 漏后段 | `['rooster', 'crackling_fire']` ✅ |

**直接送：一半变成 unknown，一半只报前 5 秒。切块：全部正确。**

## 同内容重复（不会暴露问题的情况）

| 长度 | 直接送 |
|---|---|
| 10 s（同一段 ×2） | dog 0.95 / rain 0.59 / clock_tick 0.89 / rooster 0.94 ✅ |
| 20 s（同一段 ×4） | dog 0.95 / rain 0.66 / clock_tick 0.93 / rooster 0.76 ✅ |

**这种「内容重复」的长音频看起来正常，是因为前 5 秒就够了**——
这容易掩盖问题，必须用异质内容测才发现。

## 短于 5 秒

| 长度 | dog | rain | clock_tick | rooster |
|---|---|---|---|---|
| 0.5 s | unknown | unknown | unknown | rooster(0.84) |
| 1.0 s | unknown | unknown | unknown | siren(0.56) ✗ |
| 2.5 s | dog(0.56) | unknown | water_drops(0.56) ✗ | rooster(0.71) |
| 4.0 s | dog(0.78) | unknown(0.37) | unknown(0.49) | rooster(0.93) |

**短音频大多被拒识——这是合理的**（证据不足）。
1 秒时瞬态类（rooster 的鸣叫）仍能识别，持续类（rain）不行。

## 新增接口：`predict_long()`

```python
sp = StreamPredictorV19()
r = sp.predict_long(wav, chunk_sec=5.0, hop_sec=5.0)
# {
#   "chunks": [{"start":0.0,"end":5.0,"final":"dog","final_conf":0.86,...},
#              {"start":5.0,"end":10.0,"final":"rain","final_conf":0.59,...}],
#   "summary": [("dog", 0.5), ("rain", 0.5)],
#   "n_chunks": 2, "rejected_chunks": 0
# }
```

参数：
- `chunk_sec`：块长（默认 5.0，原生长度）
- `hop_sec`：步长（默认等于块长即不重叠；设 2.5 可做半重叠）

实测：

```
dog | rain             → 0–5s dog(0.86)、5–10s rain(0.59)
clock_tick|sea_waves   → 0–5s clock_tick(0.83)、5–10s sea_waves(0.88)
dog dog rain rain(20s) → 时间轴 dog, dog, rain, rain  汇总 [('dog',0.5),('rain',0.5)]
```

**长音频不只识别出来，还带上了时间轴。**

## 使用建议

| 场景 | 做法 |
|---|---|
| 输入正好 5 秒 | `predict()` |
| 输入不固定长度 | `predict_long()`（自动切块） |
| 需要时间定位 | `predict_long()`，读 `chunks` 的 start/end |
| 极短（<2 秒） | 结果多为 unknown，属正常 |

## 一个仍然存在的限制

`predict_long` 的块是固定 5 秒**硬切**的，
如果某个声音横跨切点（比如 4–6 秒的狗叫），会被切到两块里各听一半。
缓解办法：`hop_sec=2.5` 做半重叠，取重叠区的较高置信度。

## 复现

```powershell
python dev/exp_length_compat.py   # 长度扫描
```
