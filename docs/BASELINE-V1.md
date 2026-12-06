# v1 基线存档（2026-12-02）

这是在改「多标签 BCE 读出层」之前的稳定版本。**训练/改代码前先确认能回到这里。**

## 存档位置

| 形式 | 位置 |
|---|---|
| git 提交 | `snn-audio` 仓库，commit `2c691bd`（`git log --oneline` 第一条） |
| 文件快照 | `snapshots/v1_2026-12-02.zip`（dev/docs/runs/code，约 485 KB） |
| 网络拓扑（seed 1） | `models/snn_seed1.npz`（0.36 MB，`run()` 输出逐位一致） |

数据集（41 GB）不进 git，在 `data/`，已 gitignore。

## 回滚

```powershell
cd <本仓库目录>
git checkout 2c691bd -- dev docs        # 只回滚代码/文档
# 或整体：
git reset --hard 2c691bd
# 若要换回快照：
Expand-Archive snapshots\v1_2026-12-02.zip -DestinationPath . -Force
```

## v1 的关键数字（用于回归验证）

| 实验 | 配置 | 结果 |
|---|---|---|
| ESC-50 10 类，随机 5 折 | 每类 40，MLP+temporal，seed 1 | **0.853 ± 0.041** |
| 同上，Ridge（Fisher 1000） | 网络特征 | 0.733 |
| 同上，Ridge（全维） | 网络+时间特征 | 0.777 |
| 同上，MLP 仅网络特征 | — | 0.785 |
| UrbanSound8K 10 折 | 每类 100，MLP+temporal | 0.585 ± 0.151 |
| UrbanSound8K 10 折 | 每类 200 | **0.635 ± 0.081** |
| 狗叫换源（同 40 条） | ESC→FSD50K | dog 0.85 → 0.68/0.72，总体不变 |
| 雨+雷配对片段 | 单标签 CE，算两条 | 0.887（rain 0.77 / thunder 1.00） |
| 雨+雷配对片段 | 软标签 BCE，两类 1.0/1.0 | **0.975** |

快速验证：

```powershell
python dev/run_eval.py --per-class 40 --readout mlp --temporal --seed 1 --tag verify_v1
# 期望：0.853 ± 0.041
python dev/eval_us8k.py --per-class 200 --seed 1
# 期望：0.635 ± 0.081
```

## 种子

**默认 seed = 1**（0..19 扫描里与 5 并列最好）。种子方差 ±1 个点。
`models/snn_seed1.npz` 是该种子的冻结拓扑，可脱离 numpy RNG 复现。
