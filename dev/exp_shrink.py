"""反方向：保持密度、同时缩小空间与神经元，看什么时候崩。

密度 N/L³ 固定 1200，缩放 s ∈ {1.0, 0.8, 0.65, 0.5, 0.4, 0.3}：
  N = 1200·s³  →  1200, 614, 330, 150, 77, 32
  L = s

如果自相似成立，缩小也应「基本一样」，直到神经元太少（每类不够分、每通道不够分）。
关注：Ση²/N 是否仍 ≈0.7、激活/熵是否不变、PCA-32 准确率在哪一档开始崩。

用法：python dev/exp_shrink.py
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
SCALES = (1.0, 0.8, 0.65, 0.5, 0.4, 0.3)
K_PCA = 32


def eta2(X, y, nC):
    grand = X.mean(0)
    ss_tot = ((X - grand) ** 2).sum(0) + 1e-9
    ss_b = np.zeros(X.shape[1])
    for c in range(nC):
        m = X[y == c].mean(0)
        ss_b += (m - grand) ** 2 * (y == c).sum()
    return ss_b / ss_tot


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
    print(f"{'s':>5s} {'N':>6s} {'L':>5s} {'入度':>5s} {'激活%':>6s} {'熵比':>6s} "
          f"{'余弦差':>7s} {'Ση²':>7s} {'η²/N':>6s} {'PCA32':>6s}")
    for s in SCALES:
        N = max(8, int(round(N_BASE * s ** 3)))
        L = L_BASE * s
        t0 = time.time()
        net = NetSpace(N, 12, L=L, seed=1)
        if net.indeg_syn < 1:
            print(f"{s:5.2f} {N:6d} {L:5.2f}  入度 {net.indeg_syn:.2f} —— 断连，跳过")
            out[f"s{s}"] = {"N": N, "L": L, "skipped": True}
            continue
        F = np.array([net.run(w) for w in W], dtype=np.float32)
        fired = (F > 0).mean(1)
        p = F / (F.sum(1, keepdims=True) + 1e-9)
        ent = -(p * np.log(p + 1e-12)).sum(1).mean() / np.log(N)
        G = F / (np.linalg.norm(F, axis=1, keepdims=True) + 1e-9)
        C = G @ G.T
        same = C[np.equal.outer(y, y) & ~np.eye(len(y), dtype=bool)].mean()
        diff = C[~np.equal.outer(y, y)].mean()
        X = np.hstack([F, T])
        e = eta2(X, y, nC)
        acc = pca_acc(X, y, folds, K_PCA, nC)
        out[f"s{s}"] = {"N": N, "L": L, "indeg": round(net.indeg_syn, 2),
                        "fired": round(float(fired.mean()), 4),
                        "entropy": round(float(ent), 4),
                        "gap": round(float(same - diff), 4),
                        "eta2_sum": round(float(e.sum()), 1),
                        "eta2_per_neuron": round(float(e.sum() / N), 3),
                        "pca32": round(acc, 4), "dim": int(X.shape[1]),
                        "secs": round(time.time() - t0, 0)}
        o = out[f"s{s}"]
        print(f"{s:5.2f} {N:6d} {L:5.2f} {o['indeg']:5.2f} {o['fired']*100:6.1f} "
              f"{o['entropy']:6.3f} {o['gap']:7.4f} {o['eta2_sum']:7.0f} "
              f"{o['eta2_per_neuron']:6.2f} {o['pca32']:6.3f}")

    (ROOT / "runs" / "shrink.json").write_text(
        json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print("\n→ runs/shrink.json")


if __name__ == "__main__":
    main()
