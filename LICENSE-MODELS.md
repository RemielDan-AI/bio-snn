# 模型权重许可（LICENSE-MODELS）

本仓库的**代码**按 [MIT](LICENSE) 发布。

本仓库 models/*.pt 与 
uns/*.npz 中的**训练好的模型权重**，
是由 ESC-50 数据集训练得到的**衍生作品**，因此遵守 ESC-50 的原始许可：

> **Creative Commons Attribution-NonCommercial 3.0 (CC BY-NC 3.0)**
> https://creativecommons.org/licenses/by-nc/3.0/

即：

| 允许 | 不允许 |
|---|---|
| 个人学习、研究、非商业项目中使用 | 任何商业用途（含商业产品、商业服务、收费部署） |
| 修改、再分发（须署名并保留本许可） | 去除署名后分发 |

使用或再分发这些权重时，请保留以下引用：

> Piczak, K. J. (2015). ESC: Dataset for Environmental Sound Classification.
> *Proceedings of the 23rd ACM International Conference on Multimedia*, 1015-1018.
> https://github.com/karolpiczak/ESC-50

## 训练数据说明

本仓库中**所有模型都曾使用 ESC-50 数据集训练**：

| 模型 | 训练数据 |
|---|---|
| mel-hybrid-v21.pt、stream-hybrid-v19.pt | ESC-50 全部 50 类 × 40 条（官方 5 折） |
| mixture-v20.pt | ESC-50 合成两两混合 + 单源 |
| head-multilabel.pt | ESC-50 特征 + 8 段真实环境录音的增量样本（ESC 50 类 + 6 个新增环境类） |

ESC-50 数据集与实测音频**均不包含在本仓库中**。
