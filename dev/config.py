"""bio-snn 的官方默认配置（v11，8 频带）。

所有新实验请从这里取参数，避免各自写死导致不可比。
"""
from __future__ import annotations

import numpy as np

# ---- 输入层 ----
SR = 8000                 # 采样率（8 kHz，保留 0–4 kHz，约 87% 能量）
N_CH = 8                  # 频带数（8~24 为平台；8 最省）
F_MIN, F_MAX = 100.0, 3500.0
BAND_CENTERS = np.geomspace(F_MIN, F_MAX, N_CH)
FRAMES = 40               # 40 帧 × 125 ms
STEPS_PER_FRAME = 30      # 每帧 30 个 LIF 步

# ---- 网络 ----
N = 330                   # 神经元数（规模不敏感，330 足够）
L = (N / 1200.0) ** (1 / 3)   # 0.65，保持原版密度
TAU_M = 20.0
THRESHOLD = 2.0
FIELD_GAIN = 0.5
DRIVE_GAIN = 2.0          # 原版 5.0；2.0 让突触真正参与
SYN_GAIN = 1.0            # 原版 0.05；1.0 让 syn 与 drive 可比

# ---- STDP（样本内，快速权重）----
A_PLUS = 0.4
A_MINUS = 0.2             # 比例 0.5 最佳
STDP_TAU_STEPS = 2.4      # ≈10 ms
W_MIN, W_MAX = 0.05, 3.0
W_DW_CLIP = 1.5

# ---- 读出 ----
READOUT = "MLP-512, dropout 0.3, cosine LR 200ep"
LOSS = "BCEWithLogits, pos_weight=20"
REL_THRESHOLD = 0.7       # 多标签解码：报所有 p ≥ 0.7 × max(p)

# ---- 评测 ----
SPLIT = "ESC-50 官方 5 折（meta 的 fold 列，每折 400 条）"

# ---- 默认运行模式：流式混合（v16）----
MODE = "streaming-mel-v19"     # v19: mel 64×帧 → CNN ‖ SNN，平均⊕最大池化
MODEL = "models/stream-hybrid-v19.pt"          # 流式（mel 表示，0.682 整体）
BATCH_MODEL = "models/mel-hybrid-v21.pt"       # 批量（mel + 6 类型统计量，0.681）
MIXTURE_MODEL = "models/mixture-v20.pt"   # 混合任务必须用 8 带双通道；mel 版更差（0.265 vs 0.430 @ 报 6 个）
MIXTURE_REL = 0.8          # 多标签解码的相对阈值（0.8 约报 3 个）
STREAM_FIRST_HALF = (0, 20)   # 帧 0–19 = 前 2.5 秒 → 第一印象
STREAM_SECOND_HALF = (20, 40)  # 帧 20–39 = 后 2.5 秒 → 第二意见
STREAM_CONFIRM_RULE = "support = pB'[A'] >= STREAM_TAU 则确认"
STREAM_TAU = 0.40
STREAM_REJECT_BELOW = 0.50   # 全量模型最大概率低于此值 → 输出 unknown
STREAM_CHANNELS = ["amp", "rms", "amp_smooth1s", "rms_smooth1s"]   # 双时间尺度
STREAM_STRUCTURE = "2×8×T(amp+rms) → CNN(32/64/128) ‖ (330计数+48时间) → MLP(256) → 256 → 50"

# ---- 基线成绩（v16）----
BASELINE = {
    # 流式混合（当前默认）
    "mel_stream_first_2p5s": 0.655,
    "mel_stream_full_5s": 0.675,
    "mel_stream_confirmed_tau0p30": {"acc": 0.811, "coverage": 0.700},
    "mel_stream_confirmed_tau0p40": {"acc": 0.852, "coverage": 0.613},
    "mel_stream_overall": 0.682,
    # 纯 SNN 流式（上一代）
    "stream_first_half_2p5s": 0.466,
    "stream_full_5s": 0.496,
    "stream_confirmed_tau0p30": {"acc": 0.672, "coverage": 0.516},
    # 批量
    "batch_mel_hybrid_v19": 0.666,
    "batch_mel_type_v21": 0.681,
    "batch_hybrid_cnn_snn_v18": 0.578,
    "single_source_8band": 0.4995,
    "mixture_top1": 0.4348,
    "mixture_dual_rel0p8": {"both": 0.225, "any": 0.842, "f1": 0.477, "set": 2.5},
    "mixture_dual_rel0p6": {"both": 0.430, "any": 0.949, "f1": 0.344, "set": 6.01},
    "mixture_rel0p7_any": 0.8655,
}
