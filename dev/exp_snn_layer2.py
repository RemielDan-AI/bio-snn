"""把 SNN 的输出（330 计数）转回电流，喂回 SNN 再算一遍 —— 即「第二层」。

你的设想：第一层把 5 秒输入拆成 330 个分量（像一次卷积），
把这些分量转成电流再回灌，相当于在同一张表上继续做「块选择」，
形成分层（CNN 是一次卷积选块，SNN 可以一层层选）。

实现（三层对照）：
  L1        原始：8 带 × 40 帧能量 → SNN → c1（330）        = 0.4995
  L2-static 把 c1 经随机投影成电流，**整段恒定**，喂进 SNN → c2
  L2-mix    c1 的投影 + 原始能量驱动（保留时间结构）→ c2
读出：MLP-512 + BCE pos_weight=20，官方 5 折；
特征对比：c2 / c1+c2 / 各自 + 48 时间特征

用法：python dev/exp_snn_layer2.py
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
ALPHA = 1.0


def run_layer2(net_in, net_snn, wav, c1, W2, mode):
    """c1 经 W2 投影成电流；mode='static' 整段恒定，'mix' 与原始驱动相加。"""
    env = net_in.band_energy(wav)                     # (40, 8)
    proj = W2 @ (c1 / (c1.max() + 1e-9))              # (N,)
    w = net_snn.w_base.copy()
    V = np.zeros(net_snn.n)
    pd = np.zeros(net_snn.n)
    prev = np.zeros(net_snn.n, dtype=bool)
    tp = np.zeros(net_snn.n, np.float32)
    tq = np.zeros(net_snn.n, np.float32)
    d = float(np.exp(-1.0 / TAU))
    c2 = np.zeros(net_snn.n, int)
    for t in range(NF):
        base = env[t][net_snn.ch]
        for _ in range(30):
            V0 = V.copy()
            if mode == "static":
                drive = proj * ALPHA
            else:
                drive = base + proj * ALPHA
            act = prev[net_snn.pre].astype(np.float32)
            syn = np.bincount(net_snn.post, weights=w * act * net_snn.sg, minlength=net_snn.n)
            fld = FIELD * np.bincount(net_snn.f_to, weights=pd[net_snn.f_from] * net_snn.f_decay,
                                      minlength=net_snn.n) if len(net_snn.f_to) else np.zeros(net_snn.n)
            V += (1.0 / net_snn.tau_m) * (drive * DG + syn * SG + fld - V) - 0.01
            spk = V > 2.0
            V[spk] = 0.0
            pd[:] = np.abs(V - V0)
            c2 += spk.astype(int)
            sf = spk.astype(np.float32)
            w += AP * sf[net_snn.post] * tp[net_snn.pre]
            w -= AM * sf[net_snn.pre] * tq[net_snn.post]
            np.clip(w, 0.05, 3.0, out=w)
            tp = d * tp + sf
            tq = d * tq + sf
            prev = spk
    return c2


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
    net2.ch_freq = np.geomspace(100, 3500, NCH)
    c1 = np.load(ROOT / "runs" / f"feat_nch{NCH}.npz")["F"]
    rng = np.random.default_rng(7)
    W2 = rng.normal(0, 1.0 / np.sqrt(N), size=(N, N)).astype(np.float32)

    out = {}
    for mode in ("static", "mix"):
        t0 = time.time()
        cache = ROOT / "runs" / f"feat_layer2_{mode}.npz"
        if cache.exists():
            c2 = np.load(cache)["F"]
        else:
            c2 = np.array([run_layer2(net_in, net2, w, c1[i], W2, mode)
                           for i, w in enumerate(W)], dtype=np.float32)
            np.savez_compressed(cache, F=c2)
        for tag, X in (("c2", c2), ("c2+T", np.hstack([c2, T])),
                       ("c1+c2+T", np.hstack([c1, c2, T]))):
            r = eval_both(X, y, nC, folds)
            out[f"{mode}/{tag}"] = r
            print(f"L2-{mode:6s} {tag:8s} 维度 {X.shape[1]:4d}  MLP {r['mlp']:.3f} ± {r['mlp_std']:.3f}")
        print(f"   （c2 发放率 {(c2>0).mean()*100:.1f}%  {time.time()-t0:.0f}s）")

    out["baseline_L1_c1+T"] = {"mlp": 0.4995, "dim": 378}
    print(f"\n对照 L1（c1+T）= 0.4995")
    (ROOT / "runs" / "snn_layer2.json").write_text(
        json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print("→ runs/snn_layer2.json")


if __name__ == "__main__":
    main()
