"""读出层的真正瓶颈：1200 维 vs 每类 40 条。

用已缓存的 2000 条 ESC 特征（50 类 × 40，N=1200、L=1.0），比较几种读出方式：
  linear    1248 维全量线性（现状）
  pca_k     PCA 降到 k 维再线性（k=32/64/128/256）
  ncm       最近类均值（无参数）
  lda       线性判别分析

如果降维后更好 → 瓶颈是「维度/样本数」，不是「信息量」。

用法：python dev/exp_readout_capacity.py
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
ESC = ROOT.parent / "audio-cnn" / "data" / "ESC-50-master"


def main() -> None:
    import csv
    rows = list(csv.DictReader(open(ESC / "meta" / "esc50.csv", encoding="utf-8")))
    classes = sorted({r["category"] for r in rows})
    ci = {c: i for i, c in enumerate(classes)}
    y = np.array([ci[r["category"]] for r in rows])
    F = np.load(ROOT / "runs" / "feat_core50.npz")["F"] if (ROOT / "runs" / "feat_core50.npz").exists() else None
    if F is None:
        raise SystemExit("缺 runs/feat_core50.npz")
    # 缓存顺序是「类名→类内文件序」，重建标签
    by = {}
    for r in rows:
        by.setdefault(r["category"], []).append(r)
    y = np.array([ci[c] for c in classes for _ in by[c]])
    print(f"特征 {F.shape}，类别 {len(classes)}，每类 {len(by[classes[0]])}")

    idx = np.random.default_rng(42).permutation(len(y))
    parts = np.array_split(idx, 5)
    folds = [(np.concatenate([parts[j] for j in range(5) if j != f]), parts[f]) for f in range(5)]

    def evaluate(featurizer):
        accs = []
        for tr, te in folds:
            mu = F[tr].mean(0)
            sd = F[tr].std(0) + 1e-6           # 关键：逐维标准化（否则被大尺度维度主导）
            A = (F[tr] - mu) / sd
            B = (F[te] - mu) / sd
            P = featurizer(A, B, y[tr])
            if P is None:
                continue
            accs.append(float(np.mean(P == y[te])))
        return float(np.mean(accs)) if accs else float("nan")

    def pca_linear(k):
        def run(A, B, ytr):
            # PCA（SVD）
            U, S, Vt = np.linalg.svd(A, full_matrices=False)
            W = Vt[:k].T
            A2, B2 = A @ W, B @ W
            # 最小二乘线性分类（one-hot 回归）
            Ytr = np.eye(len(classes))[ytr]
            Wc = np.linalg.solve(A2.T @ A2 + 1e-2 * np.eye(k), A2.T @ Ytr)
            return (B2 @ Wc).argmax(1)
        return run

    def ncm(A, B, ytr):
        cent = np.array([A[ytr == c].mean(0) for c in range(len(classes))])
        d = ((B[:, None, :] - cent[None]) ** 2).sum(-1)
        return d.argmin(1)

    def linear_full(A, B, ytr):
        Ytr = np.eye(len(classes))[ytr]
        Wc = np.linalg.solve(A.T @ A + 1e-1 * np.eye(A.shape[1]), A.T @ Ytr)
        return (B @ Wc).argmax(1)

    out = {}
    for k in (32, 64, 128, 256):
        out[f"pca{k}"] = round(evaluate(pca_linear(k)), 4)
        print(f"PCA-{k:<4d} + 线性   {out[f'pca{k}']:.3f}")
    out["ncm"] = round(evaluate(ncm), 4)
    out["linear_full"] = round(evaluate(linear_full), 4)
    print(f"最近类均值        {out['ncm']:.3f}")
    print(f"全维线性(ridge)   {out['linear_full']:.3f}")

    (ROOT / "runs" / "readout_capacity.json").write_text(
        json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print("\n→ runs/readout_capacity.json")


if __name__ == "__main__":
    main()
