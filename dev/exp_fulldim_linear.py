"""全维线性对比：N = 1200 / 330 / 150，不降维、直接线性读出。

每种 N 用自己原生的特征维度（N + 48），做 z-score 后：
  ridge(λ)  闭式解，扫 λ ∈ {1e-3, 1e-2, 1e-1, 1, 10}
  ncm       最近类均值（参照）
并在最后给出「λ 最优」的结果。

用途：回答「维度不同时谁更好」——小网络维度低，全维线性下过拟合更轻，
可能出现 330/150 反超 1200 的情况。

用法：python dev/exp_fulldim_linear.py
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
NS = (1200, 620, 330, 150)
LAMBDAS = (1e-3, 1e-2, 1e-1, 1.0, 10.0)


def ridge_acc(X, y, folds, lam, nC=50):
    accs = []
    for tr, te in folds:
        mu, sd = X[tr].mean(0), X[tr].std(0) + 1e-6
        A, B = (X[tr] - mu) / sd, (X[te] - mu) / sd
        Ytr = np.eye(nC)[y[tr]]
        G = A.T @ A + lam * np.eye(A.shape[1])
        W = np.linalg.solve(G, A.T @ Ytr)
        accs.append(float(np.mean((B @ W).argmax(1) == y[te])))
    return float(np.mean(accs)), float(np.std(accs))


def ncm_acc(X, y, folds, nC=50):
    accs = []
    for tr, te in folds:
        mu, sd = X[tr].mean(0), X[tr].std(0) + 1e-6
        A, B = (X[tr] - mu) / sd, (X[te] - mu) / sd
        cent = np.array([A[y[tr] == c].mean(0) for c in range(nC)])
        d = ((B[:, None, :] - cent[None]) ** 2).sum(-1)
        accs.append(float(np.mean(d.argmin(1) == y[te])))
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

    out = {}
    print(f"{'N':>5s} {'维度':>5s} " + " ".join(f"{'λ='+str(l):>13s}" for l in LAMBDAS) +
          f" {'best':>7s} {'ncm':>7s}")
    for N in NS:
        t0 = time.time()
        L = (N / 1200.0) ** (1 / 3)
        net = NetSpace(N, 12, L=L, seed=1)
        F = np.array([net.run(w) for w in W], dtype=np.float32)
        X = np.hstack([F, T])
        res = {}
        for lam in LAMBDAS:
            a, s = ridge_acc(X, y, folds, lam)
            res[f"lam{lam}"] = {"acc": round(a, 4), "std": round(s, 4)}
        a_n, s_n = ncm_acc(X, y, folds)
        best = max(res.items(), key=lambda kv: kv[1]["acc"])
        out[N] = {"dim": int(X.shape[1]), "ridge": res, "best_lam": best[0],
                  "best_acc": best[1]["acc"], "best_std": best[1]["std"],
                  "ncm": round(a_n, 4), "ncm_std": round(s_n, 4),
                  "secs": round(time.time() - t0, 0)}
        row = f"{N:5d} {X.shape[1]:5d} " + \
              " ".join(f"{res[f'lam{l}']['acc']:.3f}±{res[f'lam{l}']['std']:.3f}" for l in LAMBDAS)
        print(row + f" {best[1]['acc']:7.3f} {a_n:7.3f}")

    (ROOT / "runs" / "fulldim_linear.json").write_text(
        json.dumps({str(k): v for k, v in out.items()}, ensure_ascii=False, indent=2),
        encoding="utf-8")
    print("\n→ runs/fulldim_linear.json")


if __name__ == "__main__":
    main()
