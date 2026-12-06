# 使用与学习指南（注意事项 · 方法 · 接口）

> 适用版本：git `7f69629` 之后。模型文件：`models/mel-hybrid-v21.pt`（主干）、`models/stream-hybrid-v19.pt`（流式）、`models/mixture-v20.pt`（混合）、`models/head-multilabel.pt`（持续学习头部）

---

## 一、系统由四块组成

| 块 | 作用 | 训练成本 |
|---|---|---|
| **主干** `mel-hybrid-v21` | mel 谱 + SNN 特征 → 512 维嵌入 | 28 分钟（**只训一次，之后冻结**） |
| **流式** `stream-hybrid-v19` | 2.5 秒先给初判，5 秒确认 | 同上（同一套主干） |
| **混合** `mixture-v20` | ESC 两两混合、多标签 | 20 分钟 |
| **持续头部** `head-multilabel.pt` | 在新类/新录音上增量学习 | **3 秒/次** |

**核心设计：主干冻结，只训头部。** 新声音不动主干，所以不会遗忘，也不需要重训。

---

## 二、三种学习方法

### 方法 1：学一个全新的类

```powershell
python dev/learn_new_audio.py --file data/x.wav --labels 新风声 --shots 10
```

| 项 | 建议 |
|---|---|
| 样本量 | **10 条（50 秒）就够**；5 条也可用，10 条更稳 |
| 来源 | 同一场景的一段录音，取**中段**（避开开头淡入/静音） |
| 命名 | 用中文场景名（如「草木沙沙」），别用「类1」 |

### 方法 2：混合样本（一条音频多个标签）

```powershell
python dev/learn_new_audio.py --file data/大风夹雨.wav --labels wind,rain --shots 10
```

**什么时候必须用多标签**：一条录音里能听出两种声音（大风+雨、水流+鸟叫）。

### 方法 3：阵风挖掘（从已有录音里补「风」）

```powershell
python dev/learn_new_audio.py --gust-from data/leaves_8k.wav --env-class 树叶沙沙 --shots 30
```

自动做的事：
1. 算每 5 秒块的低频（50–400 Hz）占比
2. **≥0.55 → 阵风块**，标 `{wind, 环境类}`
3. 0.15~0.30 → 普通块，标 `{环境类}`（等量，防 wind 压倒原类）

**用途**：真正的「呼呼大风」很难录到，但草木录音里有大量阵风瞬间。

---

## 三、注意事项（都是踩过的坑）

### ⚠️ 1. 特征空间必须一致——换主干要重算所有缓存

**症状**：加了新样本后，旧类全崩（rain→wind 0.70、rooster→door_wood_creaks 0.87）。

**原因**：ESC 的嵌入是用 A 主干算的，新音频用 B 主干算的——两套嵌入不在同一空间。

**规则**：`runs/esc_emb_v21.npz` 必须与 `models/mel-hybrid-v21.pt` 同一套。
换主干 → 必须重跑 `dev/build_esc_emb_v21.py`（约 3 分钟）。

---

### ⚠️ 2. 标签必须自洽——同源录音不能两种标法

**症状**：麦田1 整段标 `{wind}`，但它的阵风块标 `{wind, 草木沙沙}` → 验收时「完全正确」从 100% 掉到 **5%**。

**规则**：如果一段录音里的阵风块标了 `{wind, 环境类}`，整段也该标 `{wind, 环境类}`。

| 录音 | 正确标法 | 错误标法 |
|---|---|---|
| 有风麦田 | `{wind, 草木沙沙}` | `wind` |
| 有风树叶 | `{wind, 树叶沙沙}` | `树叶沙沙` |
| 无风麦田（阵风仅 14%） | `草木沙沙` | — |

---

### ⚠️ 3. 不要把混合录音硬塞进单类

**症状**：把「大风+雨」并入 `wind` → wind 类准确率 0.70 → 0.60。

**原因**：那段录音高频占 49.7%（雨），与 wind 的 3% 完全不同。

**规则**：能听出两种声音就用多标签；确定是混合但只想要一个标签，就新建类（如「大风夹雨」）。

---

### ⚠️ 4. `rel` 阈值决定报几个标签

| rel | 效果 | 场合 |
|---|---|---|
| 0.80 | 报得多（相近类会一起报） | 想知道「还可能是什么」 |
| **0.90（默认）** | 干净 | **日常使用** |
| 0.95 | 极保守，可能漏掉第二个标签 | 只要一个答案 |

实测（8 段录音）：rel 0.8→0.9 让「集合完全正确」从 0.837 升到 0.931，top1 不变。

---

### ⚠️ 5. 同一段录音切出来的样本，测试必须留出

**症状**：用前 5 条训练、又用前 5 条测试 → 100%，但没有意义。

**规则**：训练取录音中段的前 N 块，测试取之后（或另一段录音）。

---

### ⚠️ 6. 「同源录音」的互串不是 bug

麦田1 与麦田2 是同一块地的两段录音，互串 20~38%。
芦苇与树叶沙沙互串 24%（芦苇有持续高频水声底噪）。

**这些是数据限制，不是模型缺陷。** 除非补更多不同场景的录音。

---

### ⚠️ 7. 指标要选对

| 任务 | 合适的指标 | 不合适的 |
|---|---|---|
| 单源分类 | top1 准确率 | — |
| 多标签/混合 | 标签集合命中率 | top1 |
| 植被录音（风时有时无） | **top1** | 集合完全匹配 |

**原因**：5 秒块里风是间歇的，同一段麦田有的块有风有的没有——「集合完全一致」天然不稳。

---

### ⚠️ 8. 阵风候选要人工听

低频占比高也可能是远处交通、雷声、车辆。
**自动筛选只是缩小范围，入库前最好听一遍。**

---

### ⚠️ 9. 不要用旧的混合模型处理域外音频

`mixture-v20` 在真实录音上会**饱和**——对所有输入都输出同一批 8~9 个类。
它只在 ESC 分布内有效；新场景请用 `head-multilabel`。

---

### ⚠️ 10. 缓存不能随便删

`runs/continual_buffer_ml.npz` 里是**全部已学样本的嵌入**（1760 条 ≈ 3.6 MB）。
删了它 = 忘掉所有增量学到的类（要回到 50 类基线则用 `--reset`）。

---

## 四、命令行接口

### `dev/learn_new_audio.py`

| 参数 | 说明 |
|---|---|
| `--file PATH` | 要学的音频（wav，任意采样率，会自动转 8 kHz 单声道） |
| `--labels a,b` | 标签，逗号分隔可多个 |
| `--shots N` | 取多少块（5 秒/块），默认 10 |
| `--gust-from PATH` | 阵风挖掘的源录音 |
| `--env-class NAME` | 阵风块的环境类 |
| `--gust-thr F` | 低频阈值，默认 0.55 |
| `--predict PATH` | 预测一个音频 |
| `--chunks N` | 预测几块（默认 3） |
| `--rel F` | 相对阈值，默认 0.9 |
| `--list` | 看缓存内容 |
| `--reset` | 清空，回 50 类基线 |

### 示例

```powershell
# 看现状
python dev/learn_new_audio.py --list

# 学新类
python dev/learn_new_audio.py --file data/boiling_8k.wav --labels 沸腾 --shots 10

# 混合
python dev/learn_new_audio.py --file data/bigwind_8k.wav --labels wind,rain --shots 10

# 阵风
python dev/learn_new_audio.py --gust-from data/leaves_8k.wav --env-class 树叶沙沙 --shots 30

# 预测
python dev/learn_new_audio.py --predict data/stream_8k.wav --chunks 3 --rel 0.9
```

---

## 五、Python 接口

### 持续学习头部（推荐）

```python
import sys; sys.path.insert(0, "dev")
from continual_api import ContinualHead

h = ContinualHead.load()

h.classes()                      # ['airplane', ..., '草木沙沙', '水声']
h.stats()                        # {'n_samples': 1760, 'n_classes': 56, 'counts': {...}}

# 预测文件
h.predict_wav("data/reeds_8k.wav", n_chunks=3)
# → [{'chunk': 0, 'start_sec': 0.0,
#     'labels': ['水边草木', 'wind'],
#     'scores': {'水边草木': 0.999, 'wind': 0.984}}, ...]

# 预测内存里的波形（numpy，单声道）
h.predict_array(wav, sr=8000, rel=0.9)

# 学新类
h.learn("data/x.wav", ["新风声"], shots=10)

# 混合标签
h.learn("data/y.wav", ["wind", "rain"], shots=10)

# 阵风挖掘
h.learn_gust("data/leaves_8k.wav", env_class="树叶沙沙", shots=30)

# 重置
h.reset()
```

**返回格式**：每个 5 秒块一个 dict，`labels` 已按分数排序；`scores` 是 sigmoid 原值（不是概率和归一）。

### 流式预测（2.5 秒初判 + 5 秒确认）

```python
from stream_predict_v19 import StreamPredictorV19

sp = StreamPredictorV19()
r = sp.predict(wav)          # wav: 5 秒、8 kHz 单声道 numpy
# {'first': 'rain', 'first_conf': 0.62,
#  'final': 'rain', 'final_conf': 0.81,
#  'confirmed': True, 'rejected': False,
#  'support': 0.74, ...}

# 长音频（半重叠切块）
sp.predict_long(wav, chunk_sec=5.0, hop_sec=2.5)
# {'chunks': [...], 'timeline': [(0.0, 'rain'), ...], 'summary': [...], 'n_chunks': N}
```

### 混合多标签（仅 ESC 分布内）

```python
from mixture_predict import MixturePredictor

mp = MixturePredictor()
mp.predict(wav, rel=0.9)
# {'classes': ['dog', 'rain'], 'scores': {...}}
```

⚠️ 不要用在真实环境录音上（会饱和）。

### 混合任务的 HTTP 服务

```powershell
python dev/mixture_service.py --serve --port 8765
```

| 端点 | 说明 |
|---|---|
| `GET /health` | 健康检查 |
| `POST /predict` | body 支持 `{"path": "..."}`、`{"base64": "..."}` 或原始字节 |

---

## 六、验证与回归

```powershell
python dev/acceptance_report.py     # 8 段真实录音 × 80 留出块（有缓存，秒级）
python dev/random_sample_test.py    # 580 条随机抽样（ESC 500 + 真实 80）
python dev/exp_label_consistency.py # 标签方案对比
```

**每次大改后至少跑前两个**，确认：
- ESC 50 类保留 ≥ 0.81
- 8 段真实录音 top1 ≥ 0.97
- 随机抽样 top1 ≥ 0.81

---

## 七、当前成绩（基准线）

| 能力 | 成绩 |
|---|---|
| ESC 50 类（官方 5 折，批量） | 0.681 |
| 流式 2.5 s / 5 s | 0.655 / 0.675 |
| 流式确认（61% 覆盖） | 0.852 |
| **ESC 50 类保留（增量头部）** | **0.822** |
| **8 段真实录音 top1** | **1.000** |
| **8 段真实录音·集合完全正确** | **0.878** |
| **580 条随机抽样 top1** | **0.819** |
| 混合样本多标签（大风+雨） | wind + rain 100% |
| 阵风块报出 wind | 86~96% |
| 增量学习成本 | **~3 秒/类** |
| 新类最少样本 | 5~10 条 |

---

## 八、常见问题

**Q：学错了怎么撤销？**
A：`--reset` 清空全部增量学习，回到 50 类。没有单条撤销——因为头部是整体重训的。
如果只是想纠正标签，重新 `--file` 一遍并不会覆盖旧的（会追加），需要先 reset 再按正确标签重建。

**Q：能不能不切 5 秒块？**
A：不能。主干是按 5 秒训练的。更长的音频用 `predict_long` 或 `predict_wav`（自动切块）。

**Q：新类和 ESC 类重名了怎么办？**
A：`--labels wind` 会**并入**已有的 wind 类（这是「加强已知类」的用法）。
要新建独立类就用不同的名字。

**Q：为什么 top1 100% 但「完全正确」只有 0.878？**
A：因为植被录音里的风是间歇的。有些块没风、却被报了 wind，集合就不完全一致。
**top1 100%** 才是这类录音的合理指标。

**Q：多久要重训主干？**
A：只有检测到域漂移（新录音的评分整体偏低）时。正常增量学习不需要。

---

## 九、文件清单

| 文件 | 作用 |
|---|---|
| `dev/continual_api.py` | **Python 接口**（推荐入口） |
| `dev/learn_new_audio.py` | 命令行学习工具 |
| `dev/build_final_head.py` | 从头重建 56 类头部（含阵风） |
| `dev/acceptance_report.py` | 8 源验收 |
| `dev/random_sample_test.py` | 随机抽样回归 |
| `dev/new_audio_predict.py` | 单文件预测 + 嵌入提取 |
| `models/head-multilabel.pt` | 头部权重 + 标签 + 归一化参数 |
| `runs/continual_buffer_ml.npz` | 经验缓存（1760 条嵌入 + 多热标签） |
| `runs/esc_emb_v21.npz` | ESC 嵌入缓存（**必须与主干配套**） |
