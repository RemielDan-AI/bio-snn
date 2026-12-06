# 水声类 + 芦苇的两种标注对比

## 一、溪流 → 水声（已改）

「溪流」重命名为 **水声**，作为水声的独立样本类。

## 二、当前头部（56 类）验证

| 源 | rel=0.8 输出 |
|---|---|
| 溪流（→水声） | **水声 100%** |
| 大风+雨 | **rain 100% + wind 100%**（多标签） |
| 芦苇 | 水边草木 100%（树叶沙沙 37%） |
| 麦田1 | wind 100%（草木沙沙 30%） |
| 竹林 | 竹林 100% |

**ESC 500 条保留：0.814**

## 三、芦苇的两种标注方式对比

| 方案 | 类数 | ESC 保留 | 各源命中 |
|---|---|---|---|
| **A 芦苇 → 水边草木（单类）** | **56** | **0.820** | 0.97~1.00 |
| B 芦苇 → {草木沙沙, 水声}（混合） | 55 | 0.810 | **1.00** |

| 对比项 | A（单类） | B（混合） |
|---|---|---|
| 语义 | 「水边草木」是一个独立场景 | 组成式：草木摩擦 + 水声 |
| ESC 保留 | **+1.0 点** | 略低 |
| 类数 | +1（56） | −1（55） |
| 泛化 | 只对这类有效 | **任何水边植被都能套用** |
| 你最初的偏好 | ✅ 首选 | 备选 |

两者差距（ESC 0.820 vs 0.810）是 5 条片段，噪声级别。

**当前保留 A（按你的首选）。** 若以后水边场景变多，B 的组成式标注更省类。

## 四、命令行（支持多标签）

```powershell
python dev/learn_new_audio.py --reset
python dev/learn_new_audio.py --file data/wheat_8k.wav   --labels wind      --shots 10
python dev/learn_new_audio.py --file data/wheat2_8k.wav  --labels 草木沙沙   --shots 10
python dev/learn_new_audio.py --file data/leaves_8k.wav  --labels 树叶沙沙   --shots 10
python dev/learn_new_audio.py --file data/bamboo_8k.wav  --labels 竹林      --shots 10
python dev/learn_new_audio.py --file data/reeds_8k.wav   --labels 水边草木   --shots 10
python dev/learn_new_audio.py --file data/boiling_8k.wav --labels 沸腾      --shots 10
python dev/learn_new_audio.py --file data/stream_8k.wav  --labels 水声      --shots 10
python dev/learn_new_audio.py --file data/bigwind_8k.wav --labels wind,rain --shots 10
```

## 五、复现

```powershell
python dev/exp_multilabel_head.py   # 多标签完整评测
```
结果：`models/head-multilabel.pt`、`runs/continual_buffer_ml.npz`
