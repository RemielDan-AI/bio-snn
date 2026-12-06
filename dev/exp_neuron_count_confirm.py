"""确认神经元数：1200 vs 614 vs 330 vs 150（40 条/类，PCA-128，5 折）。

密度恒定（L = (N/1200)^(1/3)），特征 = 神经元计数 + 48 维手工时间特征。
报准确率 ± 标准差，看 330/150 是否真的优于 1200（而不是小样本噪声）。

用法：python dev/exp_neuron_count_confirm.py
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "dev"))
from run_eval import load_temporal  # noqa: E402
from exp_space_size import load_wav, NetSpace, NF  # noqa: E402

ESC = ROOT.parent / "audio-cnn" / "data" / "ESC-50-master"
NS = (1200, 614, 330, 150)
K_PCA = 128


def pca_acc(X, y, folds, k, nC=50):
    accs = []
    for tr, te in folds:
        mu, sd = X[tr].mean(0), X[tr].std(0) + 1e-6
        A, B = (X[tr] - mu) / sd, (X[te] - mu) / sd
        U, S, Vt = np.linalg.svd(A, full_matrices=False)
        kk = min(k, len(S))
        W = Vt[:kk].T
        A2, B2 = A @ W, B @ W
        Ytr = np.eye(nC)[y[tr]]
        Wc = np.linalg.solve(A2.T @ A2 + 1e-2 * np.eye(kk), A2.T @ Ytr)
        accs.append(float(np.mean((B2 @ Wc).argmax(1) == y[te])))
    return accs


def main() -> None:
    import csv
    rows = list(csv.DictReader(open(ESC / "meta" / "esc50.csv", encoding="utf-8")))
    classes = sorted({r["category"] for r in rows})
    ci = {c: i for i, c in enumerate(classes)}
    by = {}
    for r in rows:
        by.setdefault(r["category"], []).append(ESC / "audio" / r["filename"])
    W, y = [], []
    for c in classes:
        for p in by[c]:
            W.append(load_wav(p))
            y.append(ci[c])
    y = np.array(y)
    nC = len(classes)
    idx = np.random.default_rng(42).permutation(len(y))
    parts = np.array_split(idx, 5)
    folds = [(np.concatenate([parts[j] for j in range(5) if j != f]), parts[f]) for f in range(5)]
    temporal = load_temporal(ESC)["temporal_feats"]
    T = np.array([temporal(w, n_frames=NF) for w in W], dtype=np.float32)

    out = {}
    for N in NS:
        t0 = time.time()
        L = (N / 1200.0) ** (1 / 3)
        net = NetSpace(N, 12, L=L, seed=1)
        F = np.array([net.run(w) for w in W], dtype=np.float32)
        X = np.hstack([F, T])
        accs = pca_acc(X, y, folds, K_PCA, nC)
        out[N] = {"L": round(L, 3), "indeg": round(net.indeg_syn, 2),
                  "fired": round(float((F > 0).mean()), 4),
                  "acc": round(float(np.mean(accs)), 4),
                  "std": round(float(np.std(accs)), 4),
                  "folds": [round(a, 3) for a in accs],
                  "secs": round(time.time() - t0, 0)}
        o = out[N]
        print(f"N={N:5d}  L={L:.2f}  入度 {net.indeg_syn:.2f}  激活 {o['fired']*100:.1f}%  "
              f"准确率 {o['acc']:.3f} ± {o['std']:.3f}  ({o['secs']:.0f}s)")

    (ROOT / "runs" / "neuron_count_confirm.json").write_text(
        json.dumps({str(k): v for k, v in out.items()}, ensure_ascii=False, indent=2),
        encoding="utf-8")
    print("\n→ runs/neuron_count_confirm.json")


if __name__ == "__main__":
    main()
