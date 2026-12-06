"""特征卡片：读出层到底收到了什么样的信息？

对当前最优配置（N=330 + STDP A±0.4/0.2 + drive2/syn1 + 12 带）的 378 维特征做体检：
  1. 数值形态：稀疏度、重尾程度（偏度/峰度）、量级范围
  2. 维度有效性：常数列、低 η² 列、有效秩、PC 方差曲线
  3. 两块特征（330 计数 + 48 时间）之间的关系与冗余
  4. 预处理对比：原始 / log1p / 逐样本 L2 / 逐样本 z-score
     —— 分别用 ridge 与 MLP 读出，看哪种预处理最匹配这堆数据的统计形态

结果缓存到 runs/feat_best330.npz（后续调读出可直接复用）。

用法：python dev/probe_feature_card.py
"""
from __future__ import annotations

import json
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "dev"))
from run_eval import load_temporal  # noqa: E402
from exp_fast_stdp import FastSTDPNet, load_wav, NF  # noqa: E402
from exp_stdp_window import run as run_stdp  # noqa: E402

ESC = ROOT.parent / "audio-cnn" / "data" / "ESC-50-master"
N, L = 330, (330 / 1200.0) ** (1 / 3)
DG, SG, AP, AM = 2.0, 1.0, 0.4, 0.2


def ridge_cv(X, y, folds, nC, lam=10.0):
    accs = []
    for tr, te in folds:
        mu, sd = X[tr].mean(0), X[tr].std(0) + 1e-6
        A, B = (X[tr] - mu) / sd, (X[te] - mu) / sd
        Y = np.eye(nC)[y[tr]]
        W = np.linalg.solve(A.T @ A + lam * np.eye(A.shape[1]), A.T @ Y)
        accs.append(float(np.mean((B @ W).argmax(1) == y[te])))
    return float(np.mean(accs))


def mlp_cv(X, y, folds, nC, hidden=512, epochs=100, dropout=0.3):
    accs = []
    for f, (tr, te) in enumerate(folds):
        torch.manual_seed(1000 + f)
        mu, sd = X[tr].mean(0), X[tr].std(0) + 1e-6
        A = torch.tensor((X[tr] - mu) / sd, dtype=torch.float32)
        yt = torch.tensor(y[tr])
        B = torch.tensor((X[te] - mu) / sd, dtype=torch.float32)
        m = nn.Sequential(nn.Linear(A.shape[1], hidden), nn.ReLU(), nn.Dropout(dropout),
                          nn.Linear(hidden, nC))
        opt = torch.optim.Adam(m.parameters(), lr=1e-3, weight_decay=1e-3)
        lf = nn.CrossEntropyLoss()
        for ep in range(epochs):
            perm = torch.randperm(len(A))
            for i in range(0, len(perm), 128):
                ii = perm[i:i + 128]
                loss = lf(m(A[ii]), yt[ii])
                opt.zero_grad(set_to_none=True)
                loss.backward()
                opt.step()
        m.eval()
        with torch.no_grad():
            pr = m(B).argmax(1).numpy()
        accs.append(float(np.mean(pr == y[te])))
    return float(np.mean(accs))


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

    cache = ROOT / "runs" / "feat_best330.npz"
    if cache.exists():
        d = np.load(cache)
        X, y = d["X"], d["y"]
        print(f"复用特征缓存 {X.shape}")
    else:
        t0 = time.time()
        temporal = load_temporal(ESC)["temporal_feats"]
        T = np.array([temporal(w, n_frames=NF) for w in W], dtype=np.float32)
        net = FastSTDPNet(n=N, L=L, a_plus=AP)
        F = np.array([run_stdp(net, w, DG, SG, AP, AM)[0] for w in W], dtype=np.float32)
        X = np.hstack([F, T])
        np.savez_compressed(cache, X=X, y=y)
        print(f"特征 {X.shape} ({time.time()-t0:.0f}s) → 已缓存")

    F, Tm = X[:, :N], X[:, N:]
    out = {}

    # 1. 数值形态
    allv = X.ravel()
    zero_frac = float((X == 0).mean())
    dim_zero = float((X.std(0) < 1e-9).mean())
    skew = float(np.mean(((X - X.mean(0)) ** 3).mean(0) / (X.std(0) ** 3 + 1e-9)))
    kurt = float(np.mean(((X - X.mean(0)) ** 4).mean(0) / (X.std(0) ** 4 + 1e-9)))
    print(f"稀疏度 {zero_frac*100:.1f}% 0 值；常数列 {dim_zero*100:.1f}%；"
          f"平均偏度 {skew:.2f}、峰度 {kurt:.1f}；范围 [{allv.min():.2f}, {allv.max():.0f}]")

    # 2. 维度有效性
    grand = X.mean(0)
    ss_tot = ((X - grand) ** 2).sum(0) + 1e-9
    ss_b = np.zeros(X.shape[1])
    for c in range(nC):
        m = X[y == c].mean(0)
        ss_b += (m - grand) ** 2 * (y == c).sum()
    eta2 = ss_b / ss_tot
    Xc = X - grand
    Xn = Xc / (np.linalg.norm(Xc, axis=1, keepdims=True) + 1e-9)
    s = np.linalg.svd(Xn, compute_uv=False) ** 2
    p = s / s.sum()
    print(f"η²>0.05 的维度 {(eta2>0.05).mean()*100:.1f}%  "
          f"η²<0.02 {(eta2<0.02).mean()*100:.1f}%  有效秩 {1/(p**2).sum():.1f}  "
          f"PC1 {p[0]:.3f}  PC10 {p[:10].sum():.3f}")

    # 3. 两块之间的关系
    fn = F / (np.linalg.norm(F, axis=1, keepdims=True) + 1e-9)
    tn = Tm / (np.linalg.norm(Tm, axis=1, keepdims=True) + 1e-9)
    iu = np.triu_indices(len(X), k=1)
    cross = float(np.corrcoef((fn @ fn.T)[iu], (tn @ tn.T)[iu])[0, 1])
    print(f"两块表征的样本相似度相关性 {cross:.3f}（1=几何完全冗余，0=互补）")

    # 4. 预处理对比
    def prep(kind):
        if kind == "raw":
            return X
        if kind == "log1p":
            return np.log1p(np.maximum(X, 0))
        if kind == "l2":
            return X / (np.linalg.norm(X, axis=1, keepdims=True) + 1e-9)
        if kind == "log1p_l2":
            Lx = np.log1p(np.maximum(X, 0))
            return Lx / (np.linalg.norm(Lx, axis=1, keepdims=True) + 1e-9)
        raise ValueError(kind)

    print(f"\n{'预处理':10s} {'ridge':>7s} {'MLP-512':>8s}")
    for kind in ("raw", "log1p", "l2", "log1p_l2"):
        Xp = prep(kind)
        r = ridge_cv(Xp, y, folds, nC)
        m = mlp_cv(Xp, y, folds, nC)
        out[kind] = {"ridge": round(r, 4), "mlp": round(m, 4)}
        print(f"{kind:10s} {r:7.3f} {m:8.3f}")

    out["stats"] = {"zero_frac": round(zero_frac, 4), "const_dims": round(dim_zero, 4),
                    "skew": round(skew, 2), "kurt": round(kurt, 1),
                    "eta2_gt005": round(float((eta2 > 0.05).mean()), 3),
                    "eta2_lt002": round(float((eta2 < 0.02).mean()), 3),
                    "eff_rank": round(float(1 / (p ** 2).sum()), 2),
                    "pc1": round(float(p[0]), 3), "cross_cos": round(cross, 3)}
    (ROOT / "runs" / "feature_card.json").write_text(
        json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print("\n→ runs/feature_card.json")


if __name__ == "__main__":
    main()
