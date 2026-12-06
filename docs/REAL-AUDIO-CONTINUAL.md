# 用真实新音频做持续学习：沸腾（新类）+ 麦田风声（加强 wind）

## 一、数据与处理链

实测用的两段音频是 .m4s 容器（DASH 音频段，约 70 MB / 30 分钟，**未随仓库分发**）：

| 步骤 | 做法 |
|---|---|
| 1 去混淆头 | 这类 .m4s 文件前 **9 字节**是 ASCII 数字头，去掉后才是标准 fMP4 |
| 2 解码 | ffmpeg → 单声道 8 kHz wav（AAC 48 kHz 立体声 → 8 kHz 单声道） |
| 3 切块 | 5 秒一块，每文件取 200 块（前 100 训练 / 后 100 测试） |
| 4 嵌入 | 冻结主干 `mel-hybrid-v21` → 512 维 |

脚本：`dev/new_audio_predict.py`（单文件预测）、`dev/build_esc_emb_v21.py`（ESC 嵌入重算）

## 二、当前模型的原始判断（学之前）

| 音频 | 模型说 | 置信度 |
|---|---|---|
| **沸腾**（新类型） | vacuum_cleaner（或 siren） | 0.7~0.9 |
| **麦田风声**（已知 wind + 沙沙声） | vacuum_cleaner（或 siren） | 0.6~0.96 |

两者都被判成「稳态宽带噪声」类——**模型没有「沸腾」这个概念**，
而麦田的沙沙声也没有被认成 wind（原先担心的「像雨」其实是「被判成吸尘器」）。

## 三、持续学习结果

| 阶段 | ESC 测试（500 条） | 沸腾 | 麦田 |
|---|---|---|---|
| **基线**（只学 ESC 50 类） | **0.808** | ❌ 判成 siren/vacuum | ❌ 判成 siren/vacuum |
| + 沸腾 5 条（新类 51） | — | ✅ **1.000** | — |
| **+ 麦田 50 条 → wind** | **0.842（+3.4）** | ✅ **1.000** | ✅ **wind 1.000** |

**关键：加了新类和新数据之后，ESC 旧类不但没退化，还涨了 3.4 点**
（麦田数据顺带成了 wind 类的增强样本）。

单类抽查（加强后，全部正确）：

```
rain → rain 0.985      wind → wind 0.955      sea_waves → sea_waves 0.990
dog → dog 0.998        clock_tick → clock_tick 0.999
rooster → rooster 0.998  vacuum_cleaner → vacuum_cleaner 0.993
```

## 四、成本

| 步骤 | 耗时 |
|---|---|
| 新音频嵌入（5 秒/块） | ~0.2 秒/块（5 条 1 秒） |
| 头部重训（1555 条 / 51 类） | **2.6 秒** |
| 总 | **< 5 秒一次增量更新** |

## 五、踩到的坑（重要）

**第一次实验时旧类全崩**（rain→wind 0.70、rooster→door_wood_creaks 0.87）。

原因：`runs/continual_emb.npz` 里的 ESC 嵌入是「只在任务 1+2 训练过的主干」算的，
而新音频用的是 v21 主干（见过全部 50 类）——**两套嵌入不在同一空间**，
混在一起训练头部 → 头部塌缩。

修复：用 v21 主干重算 ESC 嵌入（`runs/esc_emb_v21.npz`），
所有样本统一用同一套 mu/sd 归一化。

> **教训：持续学习里「特征空间一致性」比算法更重要。**
> 换主干必须重算全部缓存嵌入，否则数据看似正常、结果全错。

## 六、可用的命令行工具

```powershell
# 学新类（从 5 条样本开始）
python dev/learn_new_audio.py --file data/boiling_8k.wav --label 沸腾 --shots 5

# 加强已知类
python dev/learn_new_audio.py --file data/wheat_8k.wav --label wind --shots 50

# 预测
python dev/learn_new_audio.py --predict data/boiling_8k.wav --chunks 3

# 看缓存 / 清空回基线
python dev/learn_new_audio.py --list
python dev/learn_new_audio.py --reset
```

产物：`models/head-continual.pt`（可扩展头部）、`runs/continual_buffer.npz`（经验缓存）

## 七、两类学习场景的对应

| 人工听感 | 本实验 |
|---|---|
| **新类型声音**（沸腾，从未见过，且和已有声音差别不大——都是稳态噪声） | ✅ 5 条即学会（recall 1.0），ESC 不退化 |
| **已知声音加强**（麦田风声，wind 已有，沙沙声像雨但不是） | ✅ 50 条并入 wind，麦田 100% 判成 wind，且 ESC 整体 +3.4 |
| 担心「麦田被判成雨」 | 实际未发生：学之前是 vacuum_cleaner，学之后是 wind |

## 八、局限

| 项 | 说明 |
|---|---|
| ESC 保留率 | 0.808→0.842 用的是**自定 30/10 切分**（非官方折），且主干见过 ESC 全部数据，绝对值偏乐观 |
| 沸腾样本 | 来自同一段 30 分钟录音（同一锅水），同质性高 → recall 1.0 偏乐观 |
| 类别数 | 51 类；到几百类时头部容量与遗忘需要再验 |
| 无拒识联动 | 新类加入后，开集拒识阈值未重新校准 |

## 九、复现

```powershell
# 1) 解码（一次性）
ffmpeg -i <去头后的 mp4> -ac 1 -ar 8000 data/boiling_8k.wav
# 2) 学新类
python dev/learn_new_audio.py --file data/boiling_8k.wav --label 沸腾 --shots 5
# 3) 加强已知类
python dev/learn_new_audio.py --file data/wheat_8k.wav --label wind --shots 50
```
结果：`runs/real_new_audio.json`、`runs/continual_final_eval.json`
