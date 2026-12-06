"""原型兜底为什么失效？——嵌入空间的「距离不可分」诊断与修复尝试。

上一轮发现（5 条/类原型）：
  同类相似度中位 0.004，最近错类 0.005 → AUC≈0.40（**低于随机**）
即：512 维嵌入的余弦/欧氏距离**几乎不含类别信息**（头部靠的是可学习的边界，不是距离）。

本实验测 4 种让距离变得可用的做法：
  A 原始（对照）
  B PCA-64 后再算距离（降维常把 hubness 压掉）
  C 白化（ZCA）+ 余弦
  D 马氏距离（用训练集类内协方差）

指标：
  AUC（同类 vs 最近错类）
  top-1 准确率（5 条/类原型）

用法：python dev/exp_embedding_metric.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "dev"))
from official_eval import load_esc  # noqa: E402

N_SHOT = 5


def auc_of(pos, neg):
    n = min(len(neg), 400)
    return float(np.mean(pos[:, None] > neg[None, :n]))


def main() -> None:
    classes, y, fold_of = load_esc()
    nC = len(classes)
    F = np.load(ROOT / "runs" / "continual_emb.npz")["F"]
    Z = ((F - F.mean(0)) / (F.std(0) + 1e-6)).astype(np.float64)

    proto_idx = {c: np.where(y == c)[0][:N_SHOT] for c in range(nC)}
    test_idx = {c: np.where(y == c)[0][30:40] for c in range(nC)}
    tr_idx = np.concatenate([np.where(y == c)[0][:30] for c in range(40)])

    # 训练集统计（白化/降维只能用训练集）
    mu = Z[tr_idx].mean(0)
    Xc = Z[tr_idx] - mu
    cov = Xc.T @ Xc / len(Xc)
    w, V = np.linalg.eigh(cov)
    order = np.argsort(-w)
    w, V = w[order], V[:, order]

    def project(Zx, mode):
        if mode == "raw":
            return Zx
        if mode == "pca64":
            P = V[:, :64] / (np.sqrt(w[:64]) + 1e-9)     # 白化到 64 维
            return (Zx - mu) @ P
        if mode == "zca":
            P = V / (np.sqrt(np.maximum(w, 1e-9)))
            return (Zx - mu) @ P
        if mode == "pca256":
            P = V[:, :256] / (np.sqrt(w[:256]) + 1e-9)
            return (Zx - mu) @ P
        raise ValueError(mode)

    out = {}
    for mode in ("raw", "pca64", "pca256", "zca"):
        Zi = project(Z, mode)
        P = np.stack([Zi[proto_idx[c]].mean(0) for c in range(nC)])
        Pn = P / (np.linalg.norm(P, axis=1, keepdims=True) + 1e-9)
        pos, neg, correct = [], [], []
        for c in range(nC):
            idx = test_idx[c]
            z = Zi[idx]
            zn = z / (np.linalg.norm(z, axis=1, keepdims=True) + 1e-9)
            s = zn @ Pn.T
            pos.append(s[:, c])
            s2 = s.copy(); s2[:, c] = -1
            neg.append(s2.max(1))
            correct.append(s.argmax(1) == c)
        pos, neg = np.concatenate(pos), np.concatenate(neg)
        a = auc_of(pos, neg)
        acc = float(np.mean(np.concatenate(correct)))
        out[mode] = {"auc": round(a, 3), "top1": round(acc, 3),
                     "pos_med": round(float(np.median(pos)), 3),
                     "neg_med": round(float(np.median(neg)), 3)}
        print(f"{mode:7s} AUC {a:.3f}  top1 {acc:.3f}  同类中位 {np.median(pos):.3f}  "
              f"错类中位 {np.median(neg):.3f}")

    # 马氏距离（类内协方差共享）
    Zi = Z
    P = np.stack([Zi[proto_idx[c]].mean(0) for c in range(nC)])
    Xc2 = Zi[tr_idx] - Zi[tr_idx].mean(0)
    S = np.cov(Xc2.T) + 1e-3 * np.eye(Zi.shape[1])
    Si = np.linalg.inv(S)
    pos, neg, correct = [], [], []
    for c in range(nC):
        idx = test_idx[c]
        d = np.einsum("ij,jk,ik->i", Zi[idx] - P[c], Si, Zi[idx] - P[c])
        s = -d
        pos.append(s)
        ds = np.array([-np.einsum("ij,jk,ik->i", Zi[idx] - P[k], Si, Zi[idx] - P[k])
                       for k in range(nC)]).T
        ds2 = ds.copy(); ds2[:, c] = -1e9
        neg.append(ds2.max(1))
        correct.append(ds.argmax(1) == c)
    pos, neg = np.concatenate(pos), np.concatenate(neg)
    a = auc_of(pos, neg)
    acc = float(np.mean(np.concatenate(correct)))
    out["mahalanobis"] = {"auc": round(a, 3), "top1": round(acc, 3)}
    print(f"{'马氏':7s} AUC {a:.3f}  top1 {acc:.3f}")

    (ROOT / "runs" / "embedding_metric.json").write_text(
        json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print("\n→ runs/embedding_metric.json")


if __name__ == "__main__":
    main()
