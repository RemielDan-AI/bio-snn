"""信息守恒检验：扩大空间后，网络是「多了信息」还是「只是换了个摆法」？

对同一批 500 条 ESC（50 类 × 10），比较三种表示的信息量：
  input     12 带 × 40 帧的带通能量（480 维，网络的真实输入）
  neuron_L10   L=1.0 时的神经元整段计数（1200 维）
  neuron_L14   L=1.4 时的同一批（1200 维）

指标：Ση²（各类判别力总和，上限=维数）、η² 中位、有效秩（参与率）、PCA-128 准确率。
如果 input 的 Ση² ≈ neuron 的 Ση²，说明神经元层既不增信息也不减信息，
只是把输入信息重排了一遍 —— 这就是「变动性小」的量化形式。

用法：python dev/exp_information_budget.py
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
PER_CLASS = 10
CLASSES_N = 50


def eta2_stats(X, y, nC=CLASSES_N):
    grand = X.mean(0)
    ss_tot = ((X - grand) ** 2).sum(0) + 1e-9
    ss_b = np.zeros(X.shape[1])
    for c in range(nC):
        m = X[y == c].mean(0)
        ss_b += (m - grand) ** 2 * (y == c).sum()
    eta2 = ss_b / ss_tot
    return eta2


def participation_ratio(X):
    Xc = X - X.mean(0)
    s = np.linalg.svd(Xc, compute_uv=False) ** 2
    s = s / (s.sum() + 1e-12)
    return float(1.0 / (s ** 2).sum())


def pca_acc(X, y, folds, k=128):
    accs = []
    for tr, te in folds:
        mu, sd = X[tr].mean(0), X[tr].std(0) + 1e-6
        A, B = (X[tr] - mu) / sd, (X[te] - mu) / sd
        U, S, Vt = np.linalg.svd(A, full_matrices=False)
        W = Vt[:k].T
        A2, B2 = A @ W, B @ W
        Ytr = np.eye(CLASSES_N)[y[tr]]
        Wc = np.linalg.solve(A2.T @ A2 + 1e-2 * np.eye(k), A2.T @ Ytr)
        accs.append(float(np.mean((B2 @ Wc).argmax(1) == y[te])))
    return float(np.mean(accs))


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
        for p in by[c][:PER_CLASS]:
            W.append(load_wav(p))
            y.append(ci[c])
    y = np.array(y)
    idx = np.random.default_rng(42).permutation(len(y))
    parts = np.array_split(idx, 5)
    folds = [(np.concatenate([parts[j] for j in range(5) if j != f]), parts[f]) for f in range(5)]

    temporal = load_temporal(ESC)["temporal_feats"]
    net10 = NetSpace(1200, 12, L=1.0, seed=1)

    # 输入表示：12 带 × 40 帧
    t0 = time.time()
    X_in = np.array([net10.band_energy(w).ravel() for w in W], dtype=np.float32)
    X_tmp = np.array([temporal(w, n_frames=NF) for w in W], dtype=np.float32)
    input_rep = np.hstack([X_in, X_tmp])
    print(f"input {input_rep.shape} ({time.time()-t0:.0f}s)")

    reps = {"input": input_rep}
    for L in (1.0, 1.4):
        t0 = time.time()
        net = NetSpace(1200, 12, L=L, seed=1)
        F = np.array([net.run(w) for w in W], dtype=np.float32)
        reps[f"neuron_L{L}"] = np.hstack([F, X_tmp])
        print(f"neuron L={L} {F.shape} ({time.time()-t0:.0f}s)")

    out = {}
    print(f"\n{'表示':14s} {'维数':>5s} {'Ση²':>8s} {'η²中位':>7s} {'有效秩':>7s} {'PCA128':>7s}")
    for name, X in reps.items():
        e = eta2_stats(X, y)
        out[name] = {"dim": int(X.shape[1]), "eta2_sum": round(float(e.sum()), 1),
                     "eta2_median": round(float(np.median(e)), 4),
                     "eff_rank": round(participation_ratio(X), 1),
                     "pca128_acc": round(pca_acc(X, y, folds, 128), 4)}
        o = out[name]
        print(f"{name:14s} {o['dim']:5d} {o['eta2_sum']:8.1f} {o['eta2_median']:7.3f} "
              f"{o['eff_rank']:7.1f} {o['pca128_acc']:7.3f}")

    (ROOT / "runs" / "information_budget.json").write_text(
        json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print("\n→ runs/information_budget.json")


if __name__ == "__main__":
    main()
