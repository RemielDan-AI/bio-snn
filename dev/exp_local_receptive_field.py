"""给神经元加「局部感受野」：每个神经元只看某个频带的某一小段时窗。

你画的对比图说的正是这件事：
  CNN   把整张时频图切成**格子**（每个输出只看局部邻域）
  SNN   把整张图当成**几层**（每个神经元看一整个频带、把时间积分掉）

本实验把 SNN 改成前者：神经元 i 同时分配 (频带 b_i, 时窗 w_i)，
只在 t ∈ w_i 的那几帧接收驱动，其余帧为 0。
  nwin=1  → 现行（整段 5 秒），对照组
  nwin=5  → 每窗 1.0 秒
  nwin=10 → 每窗 0.5 秒
  nwin=20 → 每窗 0.25 秒
读出：MLP（计数 + 48 时间特征），官方 5 折。

用法：python dev/exp_local_receptive_field.py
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
from exp_fullband import NetBand, load_wav_sr  # noqa: E402

ESC = ROOT.parent / "audio-cnn" / "data" / "ESC-50-master"
SR, NCH, N, L = 8000, 8, 330, (330 / 1200.0) ** (1 / 3)
DG, SG, AP, AM, TAU = 2.0, 1.0, 0.4, 0.2, 2.4
NWINS = (1, 5, 10, 20)


def run_rf(net_in, net_snn, wav, nwin, win_of, seed=0):
    env = net_in.band_energy(wav)                  # (40, 8)
    frame_win = (np.arange(NF) * nwin) // NF       # 每帧属于哪个窗
    w = net_snn.w_base.copy()
    V = np.zeros(net_snn.n)
    pd = np.zeros(net_snn.n)
    prev = np.zeros(net_snn.n, dtype=bool)
    tp = np.zeros(net_snn.n, np.float32)
    tq = np.zeros(net_snn.n, np.float32)
    d = float(np.exp(-1.0 / TAU))
    c = np.zeros(net_snn.n, int)
    for t in range(NF):
        active = (win_of == frame_win[t]).astype(np.float32)   # 该帧属于哪些神经元的窗
        drive = env[t][net_snn.ch] * active
        for _ in range(30):
            V0 = V.copy()
            act = prev[net_snn.pre].astype(np.float32)
            syn = np.bincount(net_snn.post, weights=w * act * net_snn.sg, minlength=net_snn.n)
            fld = FIELD * np.bincount(net_snn.f_to, weights=pd[net_snn.f_from] * net_snn.f_decay,
                                      minlength=net_snn.n) if len(net_snn.f_to) else np.zeros(net_snn.n)
            V += (1.0 / net_snn.tau_m) * (drive * DG + syn * SG + fld - V) - 0.01
            spk = V > 2.0
            V[spk] = 0.0
            pd[:] = np.abs(V - V0)
            c += spk.astype(int)
            sf = spk.astype(np.float32)
            w += AP * sf[net_snn.post] * tp[net_snn.pre]
            w -= AM * sf[net_snn.pre] * tq[net_snn.post]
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
    T = np.array([temporal(w, n_frames=NF) for w in W], dtype=np.float32)

    net_in = NetBand(n=N, n_ch=NCH, L=L, seed=1, sr=SR, fmin=100, fmax=3500)
    net2 = FastSTDPNet(n=N, n_ch=NCH, L=L, seed=2, a_plus=AP)
    rng = np.random.default_rng(3)
    # 每个神经元随机分配一个时窗（保证每个窗都有神经元）
    win_of = (np.arange(N) + rng.integers(0, 20, N)) % 20

    out = {}
    for nwin in NWINS:
        win = win_of % nwin
        t0 = time.time()
        cache = ROOT / "runs" / f"feat_rf{nwin}.npz"
        if cache.exists():
            F = np.load(cache)["F"]
        else:
            F = np.array([run_rf(net_in, net2, w, nwin, win) for w in W], dtype=np.float32)
            np.savez_compressed(cache, F=F)
        r = eval_both(np.hstack([F, T]), y, nC, folds)
        out[nwin] = r
        print(f"nwin={nwin:2d}（每窗 {5.0/nwin:4.2f} 秒）  MLP {r['mlp']:.3f} ± {r['mlp_std']:.3f}  "
              f"发放 {(F>0).mean()*100:5.1f}%  ({time.time()-t0:.0f}s)")

    (ROOT / "runs" / "local_rf.json").write_text(
        json.dumps({str(k): v for k, v in out.items()}, ensure_ascii=False, indent=2),
        encoding="utf-8")
    print("\n→ runs/local_rf.json")


if __name__ == "__main__":
    main()
