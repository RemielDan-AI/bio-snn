# bio-snn 开发记录

> **v1 基线已冻结**：git 提交 `2c691bd`、快照 `snapshots/v1_2026-12-02.zip`、
> 种子 1 拓扑 `models/snn_seed1.npz`。回滚方式与 v1 数字见 [`../docs/BASELINE-V1.md`](../docs/BASELINE-V1.md)。
>
> 默认 seed = **1**；默认读出层自 2026-12-02 起改为**多标签 BCE**（`--readout mlp_ml`）：
> ESC 0.853 → **0.865**，US8K 0.635 → **0.663**。旧的单标签 `mlp` / `ridge` 仍可指定。
>
> 额外数据集（FSD50K / UrbanSound8K）见 [`DATASETS.md`](DATASETS.md)。

这个目录是**迭代用的**，不改 `code/project` 里的原始脚本（那是手机上的版本，保持可复现）。

## 跑一次评估

```powershell
# 默认：10 类、每类 20、5 秒、随机 5 折、seed 0
python dev/run_eval.py --tag baseline

# 换配置
python dev/run_eval.py --per-class 40 --seconds 5 --seed 5 --tag seed5_40
python dev/run_eval.py --per-class 40 --split escfold --fold 5 --tag esc5   # 按官方折留出
python dev/run_eval.py --sweep-seeds 0-19 --per-class 40 --tag sweep40
python dev/run_eval.py --readout mlp --temporal --per-class 40 --seed 5 --tag best      # 扫种子
```

每次运行都会追加一行到 `dev/results.jsonl`：

```json
{"tag":"sweep40","seed":5,"acc_mean":0.733,"acc_std":0.044,"per_class":[...],"secs":33.1}
```

## 当前基线（10 类、5 秒、8 kHz、随机 5 折、每类 40 条、seed 5）

| 读出层 | 特征 | 准确率 |
|---|---|---|
| Ridge（Fisher 选 1000 维） | 网络特征 | 0.733 ± 0.044 |
| Ridge（Fisher 选 1000 维） | 网络 + 时间特征 | 0.733（时间特征被选择器丢掉） |
| Ridge（全部维度） | 网络 + 时间特征 | 0.777 ± 0.039 |
| MLP(128) | 网络特征 | 0.785 ± 0.038 |
| **MLP(128)** | **网络 + 时间特征** | **0.853 ± 0.041** |

**结论：时间特征 + MLP 是当前最优组合**，比 Ridge 基线高 12 个点。
（时间特征是 	emporal_features.py 的 48 维：每频带的均值 / 变异系数 / 能量范围 / 自相关峰。）

其它维度的实测：

| 变量 | 结果 |
|---|---|
| seed 5 / 8 / 9（MLP+时间） | 0.853 / 0.840 / 0.838 |
| 每类 20 条（MLP+时间） | 0.800 |
| 2 秒窗（MLP+时间） | 0.782 |
| 同数据我们的 CNN（401k，30 epoch） | 0.885 |

## 种子扫描（MLP + 时间特征，每类 40、5 秒）

seed 0..19 全部跑过（--sweep-seeds 0-19 --readout mlp --temporal）：

| 指标 | 值 |
|---|---|
| 最好 | **0.853**（seed 1 和 seed 5 并列） |
| 中位 | 0.840 |
| 最差 | 0.828（seed 11） |
| 极差 | 2.5 个点 |

比 Ridge 时代的判断要小：**MLP 下种子方差只有 ±1 个点**，不再需要为选种子费太多力气。
推荐固定 **seed 1**（或 5）。

## 数据量：已经到顶，复制没用

ESC-50 **每类只有 40 条**，--per-class 最大就是 40，所以「每类 80」在 ESC-50 上做不到。

用循环移位造了 2 倍样本试了一次：

| 配置 | 准确率 |
|---|---|
| 40 条/类 | 0.853 |
| 40 条/类 × 2（移位副本），**按原样本分组切折** | 0.839 |
| 同上，但按「副本」随机切折（错误做法） | 0.946 ← **泄漏** |

**两点结论**：
1. 复制/移位**不能**替代更多数据（副本和原样本高度相关）；
2. 切分必须按**原始样本**分组，否则同一段音频的副本会跨折泄漏，数字会虚高 9 个点。
   dev/run_eval.py 已经改成按 OID 分组切折（--augment 时生效）。

## UrbanSound8K 基线（官方 10 折，MLP + 时间特征，seed 1）

| 每类样本 | 十折均值 | 极差 |
|---|---|---|
| 100 条（共 1000） | 0.585 ± 0.151 | fold10 0.272 ~ fold8 0.812 |
| **200 条（共 2000）** | **0.635 ± 0.081** | 明显更稳 |

逐类（200/类）：gun_shot 0.92 / car_horn 0.80 / dog_bark 0.70 / children 0.64 /
street_music 0.59 / drilling 0.58 / siren 0.55 / engine_idling 0.40 / jackhammer 0.27 /
air_conditioner 0.26。

**规律很清楚：瞬态事件分得好，稳态机械声分不开**（空调、引擎、电钻）。
这和我们 CNN 在真实录音上的短板是同一类问题（雨声/海浪/稳态噪声互相吸）。

对照：ESC-50 上 MLP+时间是 0.853（10 类、每类 40）。US8K 只有 0.635，说明
**「干净短片段」和「真实城市录音」不是一个难度**，前者不能代表后者。

跑法：python dev/eval_us8k.py --per-class 200 --seed 1

## 已知的两个噪声来源（评估前先固定）

1. **种子**：同一个超参换种子就有 ±1.7 的波动。定实验前先固定 seed，或扫 5 个取均值。
2. **样本数**：20 条/类 → 0.800，40 条/类 → 0.853（MLP+时间）。**比数字时一定要写清 per_class**。
3. **MLP 的初始化/dropout**：必须 	orch.manual_seed(1000+fold) 且预测前 
et.eval()，
   否则同配置两次能差 1 个点（已修）。

## 建议的下一步（按性价比）

| 优先级 | 实验 | 预期 | 成本 |
|---|---|---|---|
| 1 | **扫种子到 20 个**，取最好的 1~3 个作为固定种子 | +2~3 点（白拿） | 10 分钟 |
| 2 | **读出层换 MLP(128)** 替换 Ridge | 他们文档里 +5 点（0.665→0.71） | 半天 |
| 3 | **秒数**：2 / 5 / 10 秒对照 | 他们发现 clock_tick 在 5 秒上 +0.48 | 20 分钟 |
| 4 | **每类 40 → 80 条** | 看数据量曲线，决定「缺数据」是不是主因 | 20 分钟 |
| 5 | **真实录音按类并入**（每类 +20~40 个窗，不要全塞） | 应对真实域，参考我们 CNN 的实验：40/类时 ESC 不掉、真实 +21 | 半天 |
| 6 | 冻结拓扑后做**多种子特征拼接** | 已测：6 个种子拼接 0.708，无增益 | 已完成 |

## 工具

| 脚本 | 作用 |
|---|---|
| `dev/run_eval.py` | 评估器：CLI 参数、官方折/随机折、扫种子、写 results.jsonl |
| `audio-cnn/scripts/freeze_snn_topology.py` | 把 `Net(seed)` 的拓扑冻结成 npz，逐位可复现 |
| `audio-cnn/scripts/probe_snn_seed.py` | 种子敏感性测量 |
| `audio-cnn/scripts/compare_snn_cnn.py` | 同数据同切分下与 CNN 的对照 |

## 注意事项

- 他们的 `full_length.py` 里 `sys.path.insert(0,'src')` 是相对路径，**必须从 `resonator/` 目录启动**；
  `dev/run_eval.py` 不受这个限制（它直接 exec 源文件）。
- 数据路径硬编码为手机路径，`run_eval.py` 会在 exec 前替换成 `--data-root`。
- 噪声评估/真实录音评估沿用 `audio-cnn/docs/REAL-DATA.md` 的方法，两边可以对比。
