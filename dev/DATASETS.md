# 额外数据集：FSD50K / UrbanSound8K

## 为什么走镜像

两个数据集官方都在 Zenodo，本机**连不上**（`https://zenodo.org` 返回 http 000）。
实测 HF 镜像 `hf-mirror.com` 可用（约 1.6 MB/s），且上面有这两个数据集的 parquet 版本。

## 数据与规模

| 数据集 | 来源（镜像） | 大小 | 内容 |
|---|---|---|---|
| **UrbanSound8K** | `danavery/urbansound8K` | 16 分片 / **6.5 GB** | 8732 条城市声音，10 类，带官方 10 折划分 |
| **FSD50K** | `nateraw/fsd50k` | 31 分片 / **21.7 GB** | 51,197 条，200 类（AudioSet 本体论），带 dev/eval/test 划分 |

> 时间预估（1.6 MB/s）：US8K ≈ 70 分钟；FSD50K ≈ 3.8 小时。断点续传，中断后重跑同命令即可。

## 下载

```powershell
python dev/download_datasets.py --dataset urbansound8k
python dev/download_datasets.py --dataset fsd50k
python dev/download_datasets.py --dataset fsd50k --list-only   # 只看分片清单
```

进度：

```powershell
Get-ChildItem data\urbansound8k | Measure-Object Length -Sum |
  ForEach-Object { "{0:N1} GB" -f ($_.Sum/1GB) }
```

## 转成 wav + 标签清单

```powershell
python dev/parquet_to_wav.py --dataset urbansound8k
python dev/parquet_to_wav.py --dataset fsd50k --limit-per-class 200   # 先抽小份
```

输出：

```
data/us8k_wav/
├── wav/*.wav
├── labels.jsonl      # {"path": "wav/xx.wav", "label": "dog_bark", "fold": ...}
└── classes.json      # 类别分布
```

## 怎么用（两条路，别混）

| 路线 | 适用 | 做法 |
|---|---|---|
| **A. 扩充已有类** | 只要类别在 ESC-50 的 10 个里（US8K 的 dog_bark → dog，siren → siren 等） | 把 wav 当「额外样本」并入，**按类限额**（我们 CNN 那边验证过：每类 +40 个窗最划算，全塞会样本偏移） |
| **B. 扩类** | FSD50K 有 ESC-50 没有的类（乐器、机械、人声等） | 先在 `CLASSES` 里加新类，每类 ≥40 条，重训；评估要按新类别表重算 |

**映射表（US8K → ESC-50 可直接对应的 4 类）**：

| UrbanSound8K | ESC-50 |
|---|---|
| dog_bark | dog |
| siren | siren |
| car_horn | car_horn |
| drilling | （无对应，可归到 hand_saw 或新增） |
| 其余（air_conditioner / children_playing / engine_idling / gun_shot / jackhammer / street_music） | 无对应，要么新增类，要么当负样本 |

## 许可（重要）

- **FSD50K**：CC-BY 4.0（可商用，需署名）
- **UrbanSound8K**：**CC-BY-NC 4.0（不可商用）**

如果这套 SNN 后面要商用，US8K 只能用于内部评估/研究，不能进最终模型。

## 和我们 CNN 侧的关系

`audio-cnn` 那边已经验证过「真实数据按类并入」的比例（每类 40 个窗、占训练池 11%，ESC 不掉、真实域 +21 点）。
两边可以共用同一套抽样规则，方便横向对比。
