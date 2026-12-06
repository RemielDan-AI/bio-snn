"""输入层扩带：12 / 24 / 32 带，在当前最优网络与 MLP 读出下比较。

网络侧保持最优：N=330、L=0.65、drive2/syn1、STDP A±0.4/0.2、E/I 20%
读出：MLP-512 + 余弦 LR 200ep
特征：330 神经元计数 + 48 维时间特征（时间特征固定用 12 带定义，保证可比）

用法：python dev/exp_bands_mlp.py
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
from run_eval import load_temporal  # noqa: E402
from exp_fast_stdp import load_wav, NF  # noqa: E402
from exp_signed_ei import NetSigned, mlp_cv  # noqa: E402

ESC = ROOT.parent / "audio-cnn" / "data" / "ESC-50-master"
N, L = 330, (330 / 1200.0) ** (1 / 3)
BANDS = (12, 24, 32)


def main() -> None:
    import csv
    rows = list(csv.DictReader(open(ESC / "meta" / "esc50.csv", encoding="utf-8")))
    classes = sorted({r["category"] for r in rows})
    ci = {c: i for i, c in enumerate(classes)}
    nC = len(classes)
    by = defaultdict(list)
    for r in rows:
        by[r["category"]].append(ESC / "audio" / r["filename"])
    W, y = [], []
    for c in classes:
        for p in by[c]:
            W.append(load_wav(p))
            y.append(ci[c])
    y = np.array(y)
    idx = np.random.default_rng(42).permutation(len(y))
    parts = np.array_split(idx, 5)
    folds = [(np.concatenate([parts[j] for j in range(5) if j != f]), parts[f]) for f in range(5)]
    temporal = load_temporal(ESC)["temporal_feats"]
    T = np.array([temporal(w, n_frames=NF) for w in W], dtype=np.float32)

    out = {}
    print(f"{'带数':>4s} {'维度':>5s} {'提取耗时':>8s} {'准确率':>14s}")
    for nb in BANDS:
        cache = ROOT / "runs" / f"feat_bands{nb}.npz"
        t0 = time.time()
        if cache.exists():
            F = np.load(cache)["F"]
            t_ext = 0.0
            print(f"{nb:4d} 复用缓存", end="  ")
        else:
            net = NetSigned(n=N, n_ch=nb, L=L, p_inh=0.2)
            F = np.array([net.run(w_) for w_ in W], dtype=np.float32)
            np.savez_compressed(cache, F=F)
            t_ext = time.time() - t0
            print(f"{nb:4d} 提取 {t_ext:.0f}s", end="  ")
        X = np.hstack([F, T])
        a, s = mlp_cv(X, y, folds, nC)
        out[nb] = {"dim": int(X.shape[1]), "acc": round(a, 4), "std": round(s, 4),
                   "extract_secs": round(t_ext, 0),
                   "fired": round(float((F > 0).mean()), 4)}
        print(f"{a:.3f} ± {s:.3f}  发放 {(F>0).mean()*100:.1f}%")

    (ROOT / "runs" / "bands_mlp.json").write_text(
        json.dumps({str(k): v for k, v in out.items()}, ensure_ascii=False, indent=2),
        encoding="utf-8")
    print("\n→ runs/bands_mlp.json")


if __name__ == "__main__":
    main()
