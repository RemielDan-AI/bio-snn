"""保持「密度」不变，同时放大空间与神经元：N ∝ L³。

配置（密度 N/L³ = 1200 恒定，平均入度应保持在 ~4.5）：
  s=1.0:  N=1200,  L=1.0   （原版）
  s=1.4:  N=3293,  L=1.4
  s=2.0:  N=9600,  L=2.0

每条配置：500 条 ESC（50 类 × 10），测
  入度、激活比例、激活熵、同类/异类余弦差、类均值相似、Ση²、有效秩、PCA-128 准确率

用法：python dev/exp_density_scaling.py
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
N_BASE, L_BASE = 1200, 1.0
SCALES = (1.0, 1.4, 2.0)


def eta2_sum(X, y, nC):
    grand = X.mean(0)
    ss_tot = ((X - grand) ** 2).sum(0) + 1e-9
    ss_b = np.zeros(X.shape[1])
    for c in range(nC):
        m = X[y == c].mean(0)
        ss_b += (m - grand) ** 2 * (y == c).sum()
    return ss_b / ss_tot


def participation_ratio(X):
    Xc = X - X.mean(0)
    s = np.linalg.svd(Xc, compute_uv=False) ** 2
    s = s / (s.sum() + 1e-12)
    return float(1.0 / (s ** 2).sum())


def pca_acc(X, y, folds, k=128, nC=50):
    accs = []
    for tr, te in folds:
        mu, sd = X[tr].mean(0), X[tr].std(0) + 1e-6
        A, B = (X[tr] - mu) / sd, (X[te] - mu) / sd
        U, S, Vt = np.linalg.svd(A, full_matrices=False)
        W = Vt[: min(k, len(S))].T
        A2, B2 = A @ W, B @ W
        Ytr = np.eye(nC)[y[tr]]
        Wc = np.linalg.solve(A2.T @ A2 + 1e-2 * np.eye(A2.shape[1]), A2.T @ Ytr)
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
    nC = len(classes)
    idx = np.random.default_rng(42).permutation(len(y))
    parts = np.array_split(idx, 5)
    folds = [(np.concatenate([parts[j] for j in range(5) if j != f]), parts[f]) for f in range(5)]

    temporal = load_temporal(ESC)["temporal_feats"]
    T = np.array([temporal(w, n_frames=NF) for w in W], dtype=np.float32)

    out = {}
    for s in SCALES:
        N = int(round(N_BASE * s ** 3))
        L = L_BASE * s
        t0 = time.time()
        net = NetSpace(N, 12, L=L, seed=1)
        F = np.array([net.run(w) for w in W], dtype=np.float32)
        print(f"s={s}  N={N} L={L:.1f}  入度 {net.indeg_syn:.2f}  提取 {time.time()-t0:.0f}s")

        fired = (F > 0).mean(1)
        p = F / (F.sum(1, keepdims=True) + 1e-9)
        ent = -(p * np.log(p + 1e-12)).sum(1).mean() / np.log(N)
        G = F / (np.linalg.norm(F, axis=1, keepdims=True) + 1e-9)
        C = G @ G.T
        same = C[np.equal.outer(y, y) & ~np.eye(len(y), dtype=bool)].mean()
        diff = C[~np.equal.outer(y, y)].mean()
        cent = np.array([F[y == c].mean(0) for c in range(nC)])
        Cn = cent / (np.linalg.norm(cent, axis=1, keepdims=True) + 1e-9)
        CC = Cn @ Cn.T
        class_sim = float(CC[~np.eye(nC, dtype=bool)].mean())

        X = np.hstack([F, T])
        e = eta2_sum(X, y, nC)
        acc = pca_acc(X, y, folds, 128, nC)

        out[f"s{s}"] = {"N": N, "L": L, "indeg": round(net.indeg_syn, 2),
                        "fired": round(float(fired.mean()), 4),
                        "entropy": round(float(ent), 4),
                        "gap": round(float(same - diff), 4),
                        "class_sim": round(class_sim, 4),
                        "eta2_sum": round(float(e.sum()), 1),
                        "eta2_median": round(float(np.median(e)), 4),
                        "eff_rank": round(participation_ratio(X), 1),
                        "pca128": round(acc, 4),
                        "secs": round(time.time() - t0, 0)}
        o = out[f"s{s}"]
        print(f"   激活 {o['fired']*100:5.1f}%  熵比 {o['entropy']:.3f}  余弦差 {o['gap']:.4f}  "
              f"类均值相似 {o['class_sim']:.4f}  Ση² {o['eta2_sum']:.0f}  "
              f"有效秩 {o['eff_rank']:.1f}  PCA128 {o['pca128']:.3f}  ({o['secs']:.0f}s)")

    (ROOT / "runs" / "density_scaling.json").write_text(
        json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print("\n→ runs/density_scaling.json")


if __name__ == "__main__":
    main()
