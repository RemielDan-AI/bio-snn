"""按「频率 × 振幅」二维选神经元，再按相位顺序激活。

设计：
  330 个神经元 = 33 个频率 × 10 个振幅层级
  频率 f_i：对数间隔 100–3500 Hz
  层级 L_j：对数幅度的 10 个档位（用数据集分位数定）
  每个神经元 (i,j) 的驱动 = 高斯调谐：exp(-(logA_i − L_j)² / (2σ²))
     → 某个频率振幅落在某档，就激活那一档的神经元（其余档几乎不动）
  激活时刻 = 该频率的相位 φ_i 对应的帧内步（同频率的 10 个档同时开始）

对照：
  DC       12 带能量、恒定电流          0.509
  HARM     330 个单 bin、相位脉冲        0.483
  FL       本次：33 频率 × 10 层级、相位脉冲
  FL_s     同上但幅度用 ±3 bin 平滑

用法：python dev/exp_freq_level.py
"""
from __future__ import annotations

import json
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "dev"))
from official_eval import load_esc, official_folds, eval_both  # noqa: E402
from run_eval import load_temporal  # noqa: E402
from exp_fast_stdp import FastSTDPNet, NF, FIELD  # noqa: E402
from exp_fullband import load_wav_sr  # noqa: E402
from exp_harmonic_input import frame_spectrum, STEPS  # noqa: E402

ESC = ROOT.parent / "audio-cnn" / "data" / "ESC-50-master"
SR = 8000
N, L = 330, (330 / 1200.0) ** (1 / 3)
DG, SG, AP, AM = 2.0, 1.0, 0.4, 0.2
NFREQ, NLEV = 33, 10
WIDTH = 5


def build_levels(W, freqs, fbin, n_sample=300):
    """用数据集分位数确定 10 个对数幅度档位。"""
    rng = np.random.default_rng(0)
    idx = rng.choice(len(W), min(n_sample, len(W)), replace=False)
    vals = []
    for i in idx:
        spec, _ = frame_spectrum(W[i])
        fidx = np.clip(np.searchsorted(fbin, freqs), 0, len(fbin) - 1)
        vals.append(np.log1p(np.abs(spec)[:, fidx] * 100.0).ravel())
    v = np.concatenate(vals)
    return np.quantile(v, np.linspace(0.05, 0.95, NLEV))


def run_fl(net, wav, freqs, levels, fbin, smooth=0):
    spec, _ = frame_spectrum(wav)
    fidx = np.clip(np.searchsorted(fbin, freqs), 0, len(fbin) - 1)
    A = np.abs(spec)
    if smooth > 0:
        S = A.copy()
        for j in range(1, smooth + 1):
            S[:, j:] += A[:, :-j]
            S[:, :-j] += A[:, j:]
        A = S / (2 * smooth + 1)
    logA = np.log1p(A[:, fidx] * 100.0)                 # (nf, nfreq)
    pha = np.angle(spec)[:, fidx]
    step = np.floor((pha / (2 * np.pi)) % 1.0 * STEPS).astype(int) % STEPS   # (nf, nfreq)
    sigma = (levels[1] - levels[0]) / 2.0
    V = np.zeros(net.n)
    pd = np.zeros(net.n)
    prev = np.zeros(net.n, dtype=bool)
    c = np.zeros(net.n, int)
    # 神经元排布：n = i*NLEV + j
    for t in range(net.nf):
        g = np.exp(-((logA[t][:, None] - levels[None, :]) ** 2) / (2 * sigma ** 2))  # (nfreq, nlev)
        drive_mat = (g * 5.0).reshape(-1)                                           # (nfreq*nlev,)
        step_mat = np.repeat(step[t], NLEV)
        for k in range(STEPS):
            V0 = V.copy()
            on = (((k - step_mat) % STEPS) < WIDTH).astype(float)
            drive = drive_mat * on
            act = prev[net.pre].astype(np.float32)
            syn = np.bincount(net.post, weights=net.w_base * act * net.sg, minlength=net.n)
            fld = FIELD * np.bincount(net.f_to, weights=pd[net.f_from] * net.f_decay,
                                      minlength=net.n) if len(net.f_to) else np.zeros(net.n)
            V += (1.0 / net.tau_m) * (drive * DG + syn * SG + fld - V) - 0.01
            spk = V > 2.0
            V[spk] = 0.0
            pd[:] = np.abs(V - V0)
            c += spk.astype(int)
            prev = spk
    return c


def main() -> None:
    classes, y, fold_of = load_esc(ESC / "meta" / "esc50.csv")
    folds = official_folds(fold_of)
    nC = len(classes)
    import csv
    rows = list(csv.DictReader(open(ESC / "meta" / "esc50.csv", encoding="utf-8")))
    by = defaultdict(list)
    for r in rows:
        by[r["category"]].append(ESC / "audio" / r["filename"])
    paths = [p for c in classes for p in by[c]]
    W = [load_wav_sr(p, SR) for p in paths]
    temporal = load_temporal(ESC)["temporal_feats"]
    T = np.array([temporal(w, n_frames=NF) for w in W], dtype=np.float32)
    net = FastSTDPNet(n=N, L=L, a_plus=AP)
    freqs = np.geomspace(100.0, 3500.0, NFREQ)
    _, fbin = frame_spectrum(W[0])
    levels = build_levels(W, freqs, fbin)
    print("10 个对数幅度档位:", np.round(levels, 2))

    out = {}
    for name, smooth in (("FL 相位+频率×振幅", 0), ("FL_s ±3bin平滑", 3)):
        t0 = time.time()
        F = np.array([run_fl(net, w, freqs, levels, fbin, smooth) for w in W], dtype=np.float32)
        r = eval_both(np.hstack([F, T]), y, nC, folds)
        out[name] = r
        print(f"{name:18s} MLP {r['mlp']:.3f} ± {r['mlp_std']:.3f}  "
              f"发放 {(F>0).mean()*100:5.1f}%  ({time.time()-t0:.0f}s)")

    (ROOT / "runs" / "freq_level.json").write_text(
        json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print("\n→ runs/freq_level.json")


if __name__ == "__main__":
    main()
