"""神经元响应曲线改造：把「阈值 LIF」换成「恰好最大」的调谐曲线。

现状（实测，见下）：发放率随 drive 单调上升，没有「恰好最大」，也没有超限抑制。

本实验给每个神经元一个**偏好强度 μ_i**，响应电流改为：
  I = d · exp(−(d−μ_i)² / (2σ²))       ← 超过 μ 后指数衰减（超限抑制）
  （μ_i 在 [0, 2.5] 上分布，σ 扫 0.3 / 0.5 / 0.8）

对照：
  A 现状（阈值 LIF）        MLP 0.4995（已知）
  B 调谐曲线 σ=0.3 / 0.5 / 0.8
  C 减法抑制 I = d − α·max(0, d−μ)²，α 扫 0.5 / 1.0

评测：8 带幅度驱动 → SNN（330 神经元）→ 330 计数 + 48 时间特征 → MLP，官方 5 折。
只换神经元响应曲线，其它一切不变。

用法：python dev/exp_tuning_curve.py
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
from exp_fast_stdp import NF, FIELD  # noqa: E402
from exp_fullband import NetBand, load_wav_sr  # noqa: E402

ESC = ROOT.parent / "audio-cnn" / "data" / "ESC-50-master"
SR, NCH, N, L = 8000, 8, 330, (330 / 1200.0) ** (1 / 3)
DG, SG, AP, AM, TAU = 2.0, 1.0, 0.4, 0.2, 2.4


def make_net(seed=1, kind="lif", sigma=0.5, alpha=1.0):
    from exp_fast_stdp import FastSTDPNet
    net = FastSTDPNet(n=N, n_ch=NCH, L=L, seed=seed, a_plus=AP)
    r = np.random.default_rng(seed + 100)
    net.kind, net.sigma, net.alpha = kind, sigma, alpha
    net.mu = r.uniform(0.0, 2.5, N)          # 每个神经元的偏好强度
    return net


def run(net, env):
    w = net.w_base.copy()
    V = np.zeros(net.n)
    pd = np.zeros(net.n)
    prev = np.zeros(net.n, dtype=bool)
    tp = np.zeros(net.n, np.float32)
    tq = np.zeros(net.n, np.float32)
    d = float(np.exp(-1.0 / TAU))
    c = np.zeros(net.n, int)
    for t in range(NF):
        drive = env[t][net.ch].astype(np.float64)
        if net.kind == "tuned":
            eff = drive * np.exp(-((drive - net.mu) ** 2) / (2 * net.sigma ** 2))
        elif net.kind == "subtractive":
            eff = drive - net.alpha * np.maximum(0.0, drive - net.mu) ** 2
            eff = np.maximum(eff, 0.0)
        else:
            eff = drive
        for _ in range(30):
            V0 = V.copy()
            act = prev[net.pre].astype(np.float32)
            syn = np.bincount(net.post, weights=w * act * net.sg, minlength=net.n)
            fld = FIELD * np.bincount(net.f_to, weights=pd[net.f_from] * net.f_decay,
                                      minlength=net.n) if len(net.f_to) else np.zeros(net.n)
            V += (1.0 / net.tau_m) * (eff * DG + syn * SG + fld - V) - 0.01
            spk = V > 2.0
            V[spk] = 0.0
            pd[:] = np.abs(V - V0)
            c += spk.astype(int)
            sf = spk.astype(np.float32)
            w += AP * sf[net.post] * tp[net.pre]
            w -= AM * sf[net.pre] * tq[net.post]
            np.clip(w, 0.05, 8.0, out=w)
            tp = d * tp + sf
            tq = d * tq + sf
            prev = spk
    return c


def main() -> None:
    classes, y, fold_of = load_esc()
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
    net_in = NetBand(n=N, n_ch=NCH, L=L, seed=1, sr=SR, fmin=100, fmax=3500)
    ENV = [net_in.band_energy(w) for w in W]

    cfgs = [("A 阈值 LIF（现状）", "lif", 0.5, 1.0),
            ("B 调谐 σ=0.3", "tuned", 0.3, 1.0),
            ("B 调谐 σ=0.5", "tuned", 0.5, 1.0),
            ("B 调谐 σ=0.8", "tuned", 0.8, 1.0),
            ("C 减法抑制 α=0.5", "subtractive", 0.5, 0.5),
            ("C 减法抑制 α=1.0", "subtractive", 0.5, 1.0)]
    out = {}
    for name, kind, sigma, alpha in cfgs:
        t0 = time.time()
        net = make_net(kind=kind, sigma=sigma, alpha=alpha)
        F = np.array([run(net, e) for e in ENV], dtype=np.float32)
        r = eval_both(np.hstack([F, T]), y, nC, folds)
        out[name] = {"mlp": round(r["mlp"], 4), "std": round(r["mlp_std"], 4),
                     "fired": round(float((F > 0).mean()), 4),
                     "spikes_mean": round(float(F.sum(1).mean()), 1)}
        print(f"{name:22s} MLP {r['mlp']:.3f} ± {r['mlp_std']:.3f}  "
              f"发放 {(F>0).mean()*100:5.1f}%  平均脉冲 {F.sum(1).mean():6.0f}  ({time.time()-t0:.0f}s)")
    (ROOT / "runs" / "tuning_curve.json").write_text(
        json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print("\n→ runs/tuning_curve.json")


if __name__ == "__main__":
    main()
