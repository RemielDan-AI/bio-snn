"""突触权重与空间距离相关（并可学习一个全局衰减长度 λ）。

现状：`w_base = ones`（所有突触权重都是 1），只有电场用了 exp(-d/0.10)。
本实验：令 w_ij = exp(-d_ij / λ) / mean(...)，即**近的连得强、远的连得弱**，
扫 λ ∈ {0.03, 0.05, 0.10, 0.20, ∞(=1)}，其余全部保持默认。

若某个 λ 明显更好 → 说明「距离加权」本身是信息；
随后再把这个 λ 交给黑盒搜索微调（等价于「可学习权重」的最简形式）。

用法：python dev/exp_distance_weights.py
"""
from __future__ import annotations

import json
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "dev"))
from official_eval import load_esc, official_folds, eval_both  # noqa: E402
from run_eval import load_temporal  # noqa: E402
from exp_fast_stdp import FastSTDPNet, NF, FIELD  # noqa: E402
from exp_fullband import NetBand, load_wav_sr  # noqa: E402

ESC = ROOT.parent / "audio-cnn" / "data" / "ESC-50-master"
SR, NCH, N, L = 8000, 8, 330, (330 / 1200.0) ** (1 / 3)
DG, SG, AP, AM, TAU = 2.0, 1.0, 0.4, 0.2, 2.4
LAMS = (0.03, 0.05, 0.10, 0.20, None)


def build_net(lam):
    net = FastSTDPNet(n=N, n_ch=NCH, L=L, seed=1, a_plus=AP)
    if lam is None:
        return net
    d = np.linalg.norm(net.pos[net.pre] - net.pos[net.post], axis=1)
    w = np.exp(-d / lam).astype(np.float32)
    w = w / (w.mean() + 1e-9)          # 归一化，保持总驱动量级一致
    net.w_base = np.clip(w, 0.05, 8.0).astype(np.float32)
    return net


def run_net(net_in, net, wav):
    env = net_in.band_energy(wav)
    w = net.w_base.copy()
    V = np.zeros(net.n)
    pd = np.zeros(net.n)
    prev = np.zeros(net.n, dtype=bool)
    tp = np.zeros(net.n, np.float32)
    tq = np.zeros(net.n, np.float32)
    d = float(np.exp(-1.0 / TAU))
    c = np.zeros(net.n, int)
    for t in range(NF):
        drive = env[t][net.ch]
        for _ in range(30):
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
            np.clip(w, 0.05, 8.0, out=w)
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

    out = {}
    for lam in LAMS:
        tag = "inf(ones)" if lam is None else f"{lam:.2f}"
        cache = ROOT / "runs" / f"feat_dw_{tag.replace('.','_').replace('(','').replace(')','')}.npz"
        t0 = time.time()
        if cache.exists():
            F = np.load(cache)["F"]
        else:
            net = build_net(lam)
            F = np.array([run_net(net_in, net, w) for w in W], dtype=np.float32)
            np.savez_compressed(cache, F=F)
        r = eval_both(np.hstack([F, T]), y, nC, folds)
        out[tag] = {"mlp": r["mlp"], "std": r["mlp_std"],
                    "w_mean": float(np.mean(net.w_base)) if lam is not None else 1.0,
                    "w_min": float(np.min(net.w_base)) if lam is not None else 1.0,
                    "w_max": float(np.max(net.w_base)) if lam is not None else 1.0}
        print(f"λ={tag:10s}  MLP {r['mlp']:.3f} ± {r['mlp_std']:.3f}  "
              f"发放 {(F>0).mean()*100:5.1f}%  w范围 [{out[tag]['w_min']:.2f}, {out[tag]['w_max']:.2f}]  "
              f"({time.time()-t0:.0f}s)")

    (ROOT / "runs" / "distance_weights.json").write_text(
        json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print("\n→ runs/distance_weights.json")


if __name__ == "__main__":
    main()
