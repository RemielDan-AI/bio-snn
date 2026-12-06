"""检验一个判断：谐波相位输入的失败是不是「读出只统计计数」造成的？

同一份谐波相位注入的脉冲，换成四种读出特征：
  counts        每神经元总发放数（现行，0.483）
  counts+phase  再加「每个神经元的平均发放时刻（帧内 30 步中的相位）」
  counts+hist   再加「全局 30 步的发放直方图」（30 维，捕捉整体时间结构）
  counts+both   全都要

如果相位类特征能明显拉高 → 说明问题在读出，不在输入。

用法：python dev/exp_harmonic_readout.py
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
from exp_harmonic_input import frame_spectrum, STEPS, F_LO, F_HI  # noqa: E402

ESC = ROOT.parent / "audio-cnn" / "data" / "ESC-50-master"
SR = 8000
N, L = 330, (330 / 1200.0) ** (1 / 3)
DG, SG, AP, AM = 2.0, 1.0, 0.4, 0.2
AMP_SCALE = 5.0


def run_rich(net, wav, freqs, width=5):
    """返回 counts(N)、mean_step(N)、step_hist(30)。"""
    spec, fbin = frame_spectrum(wav)
    idx = np.clip(np.searchsorted(fbin, freqs), 0, len(fbin) - 1)
    amp = np.log1p(np.abs(spec)[:, idx] * 100.0)
    pha = np.angle(spec)[:, idx]
    step_i = np.floor((pha / (2 * np.pi)) % 1.0 * STEPS).astype(int) % STEPS
    V = np.zeros(net.n)
    pd = np.zeros(net.n)
    prev = np.zeros(net.n, dtype=bool)
    c = np.zeros(net.n, int)
    step_sum = np.zeros(net.n)          # Σ 发放时刻
    step_cnt = np.zeros(net.n)          # 发给次数
    hist = np.zeros(STEPS)              # 全局直方图
    for t in range(net.nf):
        for k in range(STEPS):
            V0 = V.copy()
            on = (((k - step_i[t]) % STEPS) < width).astype(float)
            drive = amp[t] * on * AMP_SCALE
            act = prev[net.pre].astype(np.float32)
            syn = np.bincount(net.post, weights=net.w_base * act * net.sg, minlength=net.n)
            fld = FIELD * np.bincount(net.f_to, weights=pd[net.f_from] * net.f_decay,
                                      minlength=net.n) if len(net.f_to) else np.zeros(net.n)
            V += (1.0 / net.tau_m) * (drive * DG + syn * SG + fld - V) - 0.01
            spk = V > 2.0
            V[spk] = 0.0
            pd[:] = np.abs(V - V0)
            c += spk.astype(int)
            step_sum[spk] += k
            step_cnt[spk] += 1
            hist[k] += spk.sum()
            prev = spk
    mean_step = np.where(step_cnt > 0, step_sum / np.maximum(step_cnt, 1), -1.0) / (STEPS - 1)
    return c, mean_step.astype(np.float32), hist.astype(np.float32)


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
    freqs = np.geomspace(F_LO, F_HI, N)

    cache = ROOT / "runs" / "feat_harmonic_rich.npz"
    if cache.exists():
        d = np.load(cache)
        C, MS, H = d["C"], d["MS"], d["H"]
        print(f"复用缓存 {C.shape}", end="  ")
    else:
        t0 = time.time()
        C, MS, H = [], [], []
        for w in W:
            c, ms, h = run_rich(net, w, freqs)
            C.append(c)
            MS.append(ms)
            H.append(h)
        C = np.array(C, dtype=np.float32)
        MS = np.array(MS, dtype=np.float32)
        H = np.array(H, dtype=np.float32)
        np.savez_compressed(cache, C=C, MS=MS, H=H)
        print(f"提取 {time.time()-t0:.0f}s", end="  ")

    variants = {
        "counts": np.hstack([C, T]),
        "counts+phase": np.hstack([C, MS, T]),
        "counts+hist": np.hstack([C, H, T]),
        "counts+both": np.hstack([C, MS, H, T]),
    }
    out = {}
    for name, X in variants.items():
        r = eval_both(X, y, nC, folds)
        out[name] = r
        print(f"\n{name:14s} 维度 {X.shape[1]:4d}  ridge {r['ridge']:.3f}  MLP {r['mlp']:.3f} ± {r['mlp_std']:.3f}")

    (ROOT / "runs" / "harmonic_readout.json").write_text(
        json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print("\n→ runs/harmonic_readout.json")


if __name__ == "__main__":
    main()
