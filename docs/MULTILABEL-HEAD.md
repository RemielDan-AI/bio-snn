# 多标签头部：大风+雨 同时报出 wind 和 rain

## 一、改动

| 项 | 旧（单标签） | **新（多标签）** |
|---|---|---|
| 头部输出 | softmax（互斥） | **sigmoid（独立）** |
| 损失 | 交叉熵 | **BCE + pos_weight=20** |
| 标签 | 每条 1 个 | **每条可多个（多热）** |
| 解码 | argmax | **p ≥ rel × max** |
| 大风+雨 | 只能新建「大风夹雨」类 | **{wind, rain} 两个标签** |

## 二、结果（56 类 = ESC 50 + 6 新类）

| 源 | 留出块 | rel=0.8 输出 | 多标签块 |
|---|---|---|---|
| 麦田1 | 30 | wind **100%**（草木沙沙 30%） | 9/30 |
| 麦田2 | 30 | 草木沙沙 **100%**（wind 33%） | 11/30 |
| 树叶 | 30 | 树叶沙沙 **100%**（水边草木 40%） | 12/30 |
| 竹林 | 30 | 竹林 **100%** | 0/30 |
| 芦苇 | 30 | 水边草木 **100%**（树叶沙沙 37%） | 11/30 |
| 沸腾 | 30 | 沸腾 **100%** | 0/30 |
| 溪流 | 30 | 溪流 **100%** | 0/30 |
| **大风+雨** | 30 | **rain 100% + wind 100%** | **30/30** |

**ESC 500 条 argmax 保留：0.814**（单标签版是 0.812）

## 三、关键结果

### 1. 「大风+雨」不再需要单独建类

30 块里 **30 块同时报出 wind 和 rain**——这正是你要的多标签行为。

**类数从 57（含「大风夹雨」）降到 56**，语义更准确。

### 2. 纯样本仍以正确类为主

竹林/沸腾/溪流：100% 单标签，没有共激活（它们声学上孤立）。
麦田/树叶/芦苇：主类 100%，但有 30~40% 的块同时报出相邻类——
因为 BCE 的概率分布比 softmax 平，相近的类会共激活。

### 3. ESC 保留没变

0.814 vs 单标签 0.812——**多标签没有牺牲旧类性能**。

## 四、可调项

| 参数 | 作用 |
|---|---|
| `rel`（默认 0.8） | 调高到 0.9 可减少共激活（更保守）；调低到 0.6 更宽 |
| `pos_weight`（默认 20） | 控制多标签的敏感度 |

## 五、命令行

```powershell
# 重置
python dev/learn_new_audio.py --reset

# 单标签（纯样本）
python dev/learn_new_audio.py --file data/wheat_8k.wav  --labels wind      --shots 10
python dev/learn_new_audio.py --file data/stream_8k.wav --labels 溪流      --shots 10

# 多标签（混合样本）：大风+雨
python dev/learn_new_audio.py --file data/bigwind_8k.wav --labels wind,rain --shots 10

# 预测
python dev/learn_new_audio.py --predict data/bigwind_8k.wav --chunks 3 --rel 0.8
```

产物：`models/head-multilabel.pt`、`runs/continual_buffer_ml.npz`

## 六、局限

| 项 | 说明 |
|---|---|
| ESC 的混合样本没重标 | ESC 片段本身可能含多种声音，但标签仍是单类（未做多标签重标） |
| 共激活偏高 | 相近类的块会同时报出（rel=0.8）；需要更干净就把 rel 提到 0.9 |
| 没有「水声」独立类 | 芦苇的标签是「水边草木」单标签，没有拆成 {草木沙沙, 水声} |
| 头部容量 | 56 类、256 隐层；到几百类需要扩 |

## 七、复现

```powershell
python dev/exp_multilabel_head.py   # 完整对比（含 ESC 保留、各源命中）
```
结果：`runs/multilabel_head.json`、`models/head-multilabel.pt`
