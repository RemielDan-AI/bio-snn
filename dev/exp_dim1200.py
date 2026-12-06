"""统一到 1200 维再比：给 330/150 配同样的维度预算，结果会变吗？

协议：ESC 50 类 × 40，5 折，PCA-128 + 线性。
每种 N 两个版本：
  native  用它自己的维度（N + 48）
  proj1200 用随机投影（JL）把它映射到 1200 维，再用同样的 PCA-128 读出

如果 proj1200 下 330/150 仍 ≈1200，说明小网络的信息在等维预算下也够用；
如果掉了，说明它缺的是「独立方向数」而不是神经元数。

用法：python dev/exp_dim1200.py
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
NS = (1200, 330, 150)
K_PCA = 128
DIM = 1200


def pca_acc(X, y, folds, k=K_PCA, nC=50):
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
    return float(np.mean(accs)), float(np.std(accs))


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
    idx = np.random.default_rng(42).permutation(len(y))
    parts = np.array_split(idx, 5)
    folds = [(np.concatenate([parts[j] for j in range(5) if j != f]), parts[f]) for f in range(5)]
    temporal = load_temporal(ESC)["temporal_feats"]
    T = np.array([temporal(w, n_frames=NF) for w in W], dtype=np.float32)

    rng = np.random.default_rng(7)
    out = {}
    print(f"{'N':>5s} {'原生维度':>8s} {'native':>13s} {'proj1200':>13s}")
    for N in NS:
        t0 = time.time()
        L = (N / 1200.0) ** (1 / 3)
        net = NetSpace(N, 12, L=L, seed=1)
        F = np.array([net.run(w) for w in W], dtype=np.float32)
        X = np.hstack([F, T])

        a_nat, s_nat = pca_acc(X, y, folds)
        d = X.shape[1]
        R = rng.standard_normal((d, DIM)).astype(np.float32) / np.sqrt(d)
        Xp = X @ R
        a_prj, s_prj = pca_acc(Xp, y, folds)

        out[N] = {"native_dim": int(d), "native_acc": round(a_nat, 4), "native_std": round(s_nat, 4),
                  "proj_acc": round(a_prj, 4), "proj_std": round(s_prj, 4),
                  "secs": round(time.time() - t0, 0)}
        print(f"{N:5d} {d:8d} {a_nat:8.3f}±{s_nat:.3f} {a_prj:8.3f}±{s_prj:.3f}")

    (ROOT / "runs" / "dim1200.json").write_text(
        json.dumps({str(k): v for k, v in out.items()}, ensure_ascii=False, indent=2),
        encoding="utf-8")
    print("\n→ runs/dim1200.json")


if __name__ == "__main__":
    main()
