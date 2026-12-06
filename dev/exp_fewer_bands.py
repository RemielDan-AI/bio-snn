"""更少频带会更好吗？扫 n_ch = 3 / 4 / 6 / 8 / 12（其余保持现行最优）。

- 频带中心：geomspace(100, 3500, n_ch)
- 330 个神经元随机分配到 n_ch 个带（每带 330/n_ch 个）
- 恒定电流、STDP、官方 5 折、MLP 读出

用法：python dev/exp_fewer_bands.py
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
from exp_fast_stdp import FastSTDPNet, NF  # noqa: E402
from exp_fullband import NetBand, load_wav_sr, run_one  # noqa: E402

ESC = ROOT.parent / "audio-cnn" / "data" / "ESC-50-master"
SR = 8000
N, L = 330, (330 / 1200.0) ** (1 / 3)
CH_LIST = (3, 4, 6, 8, 12)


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

    out = {}
    print(f"{'带数':>4s} {'每带神经元':>8s} {'带宽':>18s} {'发放率':>7s} {'MLP':>14s}")
    for nch in CH_LIST:
        cache = ROOT / "runs" / f"feat_nch{nch}.npz"
        t0 = time.time()
        if cache.exists():
            F = np.load(cache)["F"]
        else:
            net = NetBand(n=N, n_ch=nch, L=L, seed=1, sr=SR, fmin=100, fmax=3500)
            F = np.array([run_one(net, w) for w in W], dtype=np.float32)
            np.savez_compressed(cache, F=F)
        X = np.hstack([F, T])
        r = eval_both(X, y, nC, folds)
        out[nch] = r
        f0 = np.geomspace(100, 3500, nch)
        bw = (f0 * 1.4 - f0 * 0.7).mean()
        print(f"{nch:4d} {N//nch:8d} {bw:12.0f} Hz 均值  {r['mlp_std']*0+ (F>0).mean()*100:6.1f}% "
              f"{r['mlp']:.3f} ± {r['mlp_std']:.3f}  ({time.time()-t0:.0f}s)")

    (ROOT / "runs" / "fewer_bands.json").write_text(
        json.dumps({str(k): v for k, v in out.items()}, ensure_ascii=False, indent=2),
        encoding="utf-8")
    print("\n→ runs/fewer_bands.json")


if __name__ == "__main__":
    main()
