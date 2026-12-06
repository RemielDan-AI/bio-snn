"""时间分辨率是不是关键？SNN 的 40 帧 vs 80 / 160 帧（CNN 用的是 500 帧）。

对照已知：
  CNN（mel 64 × 500 帧，22 kHz）              0.619
  CNN（同一份 8 带 × 40 帧能量）              0.564
  SNN（8 带 × 40 帧 → 330 计数 + 48 时间）    0.4995
  MLP（8 带 × 40 帧原始能量）                 0.359

本实验只改 SNN 的 n_frames（8 带不变，每帧仍 30 个 LIF 步）：
  40 帧  = 125 ms/帧，总 1200 步（现行）
  80 帧  = 62.5 ms/帧，总 2400 步
  160 帧 = 31.25 ms/帧，总 4800 步

用法：python dev/exp_time_resolution.py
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
from exp_fast_stdp import FastSTDPNet, FIELD  # noqa: E402
from exp_fullband import load_wav_sr  # noqa: E402

ESC = ROOT.parent / "audio-cnn" / "data" / "ESC-50-master"
SR, NCH, N, L = 8000, 8, 330, (330 / 1200.0) ** (1 / 3)
DG, SG, AP, AM, TAU = 2.0, 1.0, 0.4, 0.2, 2.4
FRAMES = (40, 80, 160)


def make_net(nf):
    net = FastSTDPNet(n=N, n_ch=NCH, L=L, seed=1, a_plus=AP)
    net.nf = nf
    net.ch_freq = np.geomspace(100, 3500, NCH)
    return net


def band_energy(net, wav, nf):
    T = nf
    seg = len(wav) // T
    env = np.zeros((T, net.nch))
    from scipy.signal import butter, filtfilt
    for c in range(net.nch):
        f0 = net.ch_freq[c]
        b, a = butter(2, [max(20, f0 * 0.7) / 4000, min(3999, f0 * 1.4) / 4000], btype="band")
        f = filtfilt(b, a, wav)
        for t in range(T):
            s = f[t * seg:(t + 1) * seg]
            env[t, c] = np.abs(s).mean() if len(s) else 0
    return np.log1p(env * 100)


def run_net(net, wav, nf, steps=30):
    env = band_energy(net, wav, nf)
    w = net.w_base.copy()
    V = np.zeros(net.n)
    pd = np.zeros(net.n)
    prev = np.zeros(net.n, dtype=bool)
    tp = np.zeros(net.n, np.float32)
    tq = np.zeros(net.n, np.float32)
    d = float(np.exp(-1.0 / TAU))
    c = np.zeros(net.n, int)
    for t in range(nf):
        drive = env[t][net.ch]
        for _ in range(steps):
            V0 = V.copy()
            act = prev[net.pre].astype(np.float32)
            syn = np.bincount(net.post, weights=w * act * net.sg, minlength=net.n)
            fld = FIELD * np.bincount(net.f_to, weights=pd[net.f_from] * net.f_decay,
                                      minlength=net.n) if len(net.f_to) else np.zeros(net.n)
            V += (1.0 / net.tau_m) * (drive * DG + syn * SG + fld - V) - 0.01
            spk = V > 2.0
            V[spk] = 0.0
            pd[:] = np.abs(V - V0)
            c += spk.astype(int)
            sf = spk.astype(np.float32)
            w += AP * sf[net.post] * tp[net.pre]
            w -= AM * sf[net.pre] * tq[net.post]
            np.clip(w, 0.05, 3.0, out=w)
            tp = d * tp + sf
            tq = d * tq + sf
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
    T = np.array([temporal(w, n_frames=40) for w in W], dtype=np.float32)

    out = {}
    for nf in FRAMES:
        cache = ROOT / "runs" / f"feat_nf{nf}.npz"
        t0 = time.time()
        if cache.exists():
            F = np.load(cache)["F"]
        else:
            net = make_net(nf)
            F = np.array([run_net(net, w, nf) for w in W], dtype=np.float32)
            np.savez_compressed(cache, F=F)
        r = eval_both(np.hstack([F, T]), y, nC, folds)
        out[nf] = r
        print(f"n_frames={nf:3d} ({125000//nf} ms/帧, 总 {nf*30} 步)  MLP {r['mlp']:.3f} ± "
              f"{r['mlp_std']:.3f}  发放 {(F>0).mean()*100:5.1f}%  ({time.time()-t0:.0f}s)")

    (ROOT / "runs" / "time_resolution.json").write_text(
        json.dumps({str(k): v for k, v in out.items()}, ensure_ascii=False, indent=2),
        encoding="utf-8")
    print("\n→ runs/time_resolution.json")


if __name__ == "__main__":
    main()
