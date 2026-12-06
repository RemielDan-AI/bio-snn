# 统一样本池（data/pool）

目录按「数据集 / 类别」两级存放，ESC-50 / UrbanSound8K / 真实录音用**硬链接**（不占额外空间），
FSD50K 是从 parquet 里抽出来的实体文件。

```
data/pool/
├── esc50/<class>/*.wav       2000 条 / 50 类
├── us8k/<class>/*.wav        8732 条 / 10 类
├── real/<class>/*.wav        6 条（20 分钟长录音，未切）
├── fsd50k/<class>/*.wav      7241 条 / 18 类（含目标类的片段）
└── manifest.jsonl            17979 行，每条记录 path/source/class(/n_labels/orig_labels)
```

## 合并后每类数量（按 ESC-50 类名归并）

| 类 | ESC-50 | US8K | 真实 | FSD50K | 合计 |
|---|---|---|---|---|---|
| dog | 40 | 1000 | 0 | 752 | **1792** |
| water_drops | 40 | 0 | 0 | 1360 | 1400 |
| siren | 40 | 929 | 0 | 77 | 1046 |
| laughing | 40 | 0 | 0 | 933 | 973 |
| crackling_fire | 40 | 0 | 1 | 579 | 620 |
| car_horn | 40 | 429 | 0 | 115 | 584 |
| chirping_birds | 40 | 0 | 1 | 502 | 543 |
| rain | 40 | 0 | 1 | 500 | 541 |
| thunderstorm | 40 | 0 | 0 | 469 | 509 |
| clapping | 40 | 0 | 0 | 378 | 418 |
| clock_tick | 40 | 0 | 2 | 298 | 340 |
| wind | 40 | 0 | 0 | 294 | 334 |
| coughing | 40 | 0 | 0 | 279 | 319 |
| sea_waves | 40 | 0 | 1 | 239 | 280 |
| rooster | 40 | 0 | 0 | 212 | 252 |
| crying_baby | 40 | 0 | 0 | 109 | 149 |
| church_bells | 40 | 0 | 0 | 81 | 121 |
| sneezing | 40 | 0 | 0 | 64 | 104 |
| 其余 42 类 | 40 | — | — | 0 | 40 |

## 一个必须知道的坑：FSD50K 的「单标签」几乎不存在于叶子类

FSD50K 的标签是 AudioSet 本体论的**多层级**标注：一条狗叫会同时标 `Dog` + `Animal` +
`Domestic_sounds_and_home_sounds`。所以：

| 类 | 片段数 | 标签数分布 |
|---|---|---|
| dog | 752 | 3 个 285、4 个 432、5 个 19 … |
| car_horn | 115 | 5 个 75、6 个 32 … |
| chirping_birds | 502 | 4 个 265、5 个 168 … |
| rain | 500 | 2 个 196、4 个 155 … |
| thunderstorm | 469 | 2 个 278、4 个 151 … |

**按「标签数 ≤2」筛干净样本时，dog / car_horn / birds / rooster 会直接归零**（上表已显示）。
正确的干净判据不是「标签总数」，而是**去掉父类后的叶子标签数**：

```
父类（不算污染）：Animal, Domestic_sounds_and_home_sounds, Vehicle, Human_voice,
                 Music, Musical_instrument, Mechanisms, Tools, Liquid, Water ...
叶子标签 == 目标类  → 认为是干净样本
```

这一步还没做，是下一步要补的（`build_pool.py` 里加 `--parent-filter`）。

## 复现

```powershell
python dev/build_pool.py --sources all      # 建池（FSD50K 抽取约 4 分钟）
python dev/build_pool.py --stats-only       # 只统计
python dev/pool_report.py                   # 打印合并表
```

产出：`data/pool/manifest.jsonl`、`runs/pool_stats.json`。
