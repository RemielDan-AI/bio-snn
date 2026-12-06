# bio-snn · 仿生脉冲神经网络音频识别系统

面向移动端的、种子构造的脉冲神经网络（SNN）音频识别系统。在 **ESC-50**（50 类环境声）上做单源分类，并支持**持续学习**：用 5~10 条样本即可教会系统一个新声音，不遗忘旧类。

## 成绩（全部为实测，非估计）

| 能力 | 成绩 |
|---|---|
| ESC-50 单源（官方 5 折，批量 mel 模型） | **0.681 ± 0.013** |
| 流式：2.5 秒初判 / 5 秒确认 | 0.655 / 0.675 |
| 流式确认答案（61% 覆盖） | **0.852** |
| ESC 混合（两源） | both 0.207 / any 0.827 / F1 0.441 |
| ESC 50 类保留（增量头部） | **0.822** |
| 8 段真实环境录音 top1 | **1.000** |
| 8 段真实录音·标签集合完全正确 | 0.878 |
| 580 条随机抽样 top1 | 0.819 |
| 增量学习成本 | **约 3 秒/类** |
| 新类最少样本 | 5~10 条（25~50 秒） |

## 结构

```
models/     训练好的模型（27.8 MB）
  mel-hybrid-v21.pt      主干：mel 64×300 + SNN 特征 → 512 维（批量单源）
  stream-hybrid-v19.pt   流式：2.5s 初判 + 5s 确认 + 开集拒识
  mixture-v20.pt         混合多标签（8 带双通道 CNN）
  head-multilabel.pt     持续学习头部（56 类，sigmoid + BCE）
dev/        代码（169 个脚本，全部可直接运行）
docs/       107 份实验记录与设计文档（含负结果）
runs/       两个小缓存（ESC 嵌入、经验缓存），用于直接推理与增量学习
```

## 快速开始

```powershell
# 环境：Python 3.10+，需要 numpy scipy torch librosa soundfile
pip install numpy scipy torch librosa soundfile

# 1) 预测一段音频（持续学习头部，支持多标签）
python dev/learn_new_audio.py --predict your.wav --chunks 3 --rel 0.9

# 2) 学一个新声音（10 条 5 秒样本，约 3 秒完成）
python dev/learn_new_audio.py --file your_new_sound.wav --labels 新风声 --shots 10

# 3) 混合样本（一条录音里两种声音）
python dev/learn_new_audio.py --file rain_wind.wav --labels wind,rain --shots 10
```

Python 接口：

```python
import sys; sys.path.insert(0, "dev")
from continual_api import ContinualHead

h = ContinualHead.load()
h.predict_wav("your.wav", n_chunks=3)
# → [{'chunk': 0, 'labels': ['水边草木', 'wind'], 'scores': {...}}, ...]
h.learn("new.wav", ["新风声"], shots=10)
```

## 核心结论

- **mel 表示**是单源任务的关键（+8.8 点）；混合任务必须用 **8 带功率**（mel 破坏功率可加性，0.265 vs 0.430）
- **主干冻结 + 特征回放 + 可扩展头部**是持续学习的最优解：遗忘从 −45.8（无回放）压到 −11.2，几乎追平联合训练
- **多标签头部**让混合样本（大风+雨）同时报出两个类，避免类数膨胀
- **原型/最近邻兜底不可行**：5 条样本的嵌入距离 AUC 0.41（低于随机），嵌入是为分类边界训练的、不是度量友好的
- 一批**被证否的方向**记录在 `docs/`：调神经元数量、调突触权重、STDP、注意力读出、多窗口、滤波器调参、把声音类型当路由门

## 文档

| 文档 | 内容 |
|---|---|
| `docs/USAGE-NOTES.md` | **使用方法 + 10 条注意事项 + 全部接口** |
| `docs/ACCEPTANCE-REPORT.md` | 8 段真实录音验收 |
| `docs/FINAL-ACCEPTANCE-V2.md` | 阵风挖掘 + 标签一致性修正后的完整验收 |
| `docs/CONTINUAL-LEARNING-RESULT.md` | 持续学习实测（回放 vs 无回放） |
| `docs/PROTOTYPE-FALLBACK-NEGATIVE.md` | 原型兜底的负结果 |
| `docs/MULTILABEL-HEAD.md` | 多标签头部设计 |
| `docs/GUST-AS-WIND.md` | 从已有录音里挖掘阵风样本 |

## 训练数据说明（重要）

**本仓库中所有模型都曾使用 ESC-50 数据集训练。**

| 模型 | 训练数据 |
|---|---|
| `mel-hybrid-v21.pt`、`stream-hybrid-v19.pt` | ESC-50 全部 50 类 × 40 条（官方 5 折） |
| `mixture-v20.pt` | ESC-50 合成两两混合 + 单源 |
| `head-multilabel.pt` | ESC-50 特征 + 8 段真实录音的增量样本（ESC 50 类 + 6 个新增环境类） |

ESC-50 由 Karol J. Piczak 发布，许可为 **CC BY-NC 3.0（署名-非商业性使用）**。
使用这些模型时请遵守该许可，并引用：

> Piczak, K. J. (2015). ESC: Dataset for Environmental Sound Classification.
> *Proceedings of the 23rd ACM International Conference on Multimedia*, 1015–1018.
> https://github.com/karolpiczak/ESC-50

**数据集与音频文件不包含在本仓库中**（体积与版权原因）。
复现训练需自行下载 ESC-50 到 `../audio-cnn/data/ESC-50-master`，
再运行 `dev/build_esc_emb_v21.py` 重建嵌入缓存。

## 许可

| 对象 | 许可 |
|---|---|
| **代码**（`dev/` 下全部脚本） | [MIT](LICENSE) |
| **模型权重**（`models/*.pt`、`runs/*.npz`） | **CC BY-NC 3.0**（ESC-50 衍生作品，仅限非商业用途） |

代码见 [LICENSE](LICENSE)（MIT）；模型权重见 [LICENSE-MODELS.md](LICENSE-MODELS.md)（CC BY-NC 3.0）。

## 如何引用

如果这个项目对你的研究或工作有帮助，请引用：

`ibtex
@software{bio_snn_2026,
  title  = {bio-snn: Spiking Neural Network Audio Recognition with Continual Learning},
  author = {RemielDan-AI},
  year   = {2026},
  url    = {https://github.com/RemielDan-AI/bio-snn},
  note   = {MIT (code) / CC BY-NC 3.0 (models)}
}
`

模型由 ESC-50 训练得出，使用时请同时引用数据集：

`ibtex
@inproceedings{piczak2015esc,
  title     = {ESC: Dataset for Environmental Sound Classification},
  author    = {Piczak, Karol J.},
  booktitle = {Proceedings of the 23rd ACM International Conference on Multimedia},
  pages     = {1015--1018},
  year      = {2015},
  doi       = {10.1145/2733373.2806390}
}
`

仓库根目录的 CITATION.cff 已包含上述信息，GitHub 会显示「Cite this repository」按钮。
