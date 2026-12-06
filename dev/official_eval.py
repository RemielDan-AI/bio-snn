"""统一评测：ESC-50 官方 5 折（meta 的 fold 列），ridge 与 MLP 两种读出。

任何缓存的 (特征矩阵, 标签) 都可以直接进来评，避免各脚本各自随机切折。

用法：
    from official_eval import official_folds, load_esc, eval_both
"""
from __future__ import annotations

import csv
from pathlib import Path

import numpy as np


def load_esc(meta: Path | None = None):
    """返回 (classes, y, fold_of)，顺序为「类名 → 类内 meta 顺序」，与特征缓存一致。"""
    meta = meta or (Path(__file__).resolve().parent.parent.parent
                    / "audio-cnn" / "data" / "ESC-50-master" / "meta" / "esc50.csv")
    rows = list(csv.DictReader(open(meta, encoding="utf-8")))
    classes = sorted({r["category"] for r in rows})
    ci = {c: i for i, c in enumerate(classes)}
    by = {}
    for r in rows:
        by.setdefault(r["category"], []).append(r)
    y = np.array([ci[c] for c in classes for _ in by[c]])
    fold_of = np.array([int(r["fold"]) for c in classes for r in by[c]])
    return classes, y, fold_of


def official_folds(fold_of, k: int = 5):
    return [(np.where(fold_of != f)[0], np.where(fold_of == f)[0]) for f in range(1, k + 1)]


def ridge_cv(X, y, folds, nC, lam=10.0):
    accs = []
    for tr, te in folds:
        mu, sd = X[tr].mean(0), X[tr].std(0) + 1e-6
        A, B = (X[tr] - mu) / sd, (X[te] - mu) / sd
        Y = np.eye(nC)[y[tr]]
        W = np.linalg.solve(A.T @ A + lam * np.eye(A.shape[1]), A.T @ Y)
        accs.append(float(np.mean((B @ W).argmax(1) == y[te])))
    return float(np.mean(accs)), float(np.std(accs))


def mlp_cv(X, y, folds, nC, hidden=512, epochs=150, dropout=0.3, seed_base=1000):
    import torch
    import torch.nn as nn
    accs = []
    for f, (tr, te) in enumerate(folds):
        torch.manual_seed(seed_base + f)
        mu, sd = X[tr].mean(0), X[tr].std(0) + 1e-6
        A = torch.tensor((X[tr] - mu) / sd, dtype=torch.float32)
        yt = torch.tensor(y[tr])
        B = torch.tensor((X[te] - mu) / sd, dtype=torch.float32)
        m = nn.Sequential(nn.Linear(A.shape[1], hidden), nn.ReLU(), nn.Dropout(dropout),
                          nn.Linear(hidden, nC))
        opt = torch.optim.Adam(m.parameters(), lr=1e-3, weight_decay=1e-3)
        sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
        lf = nn.CrossEntropyLoss()
        for ep in range(epochs):
            perm = torch.randperm(len(A))
            for i in range(0, len(perm), 128):
                ii = perm[i:i + 128]
                loss = lf(m(A[ii]), yt[ii])
                opt.zero_grad(set_to_none=True)
                loss.backward()
                opt.step()
            sch.step()
        m.eval()
        with torch.no_grad():
            pr = m(B).argmax(1).numpy()
        accs.append(float(np.mean(pr == y[te])))
    return float(np.mean(accs)), float(np.std(accs))


def eval_both(X, y, nC, folds, mlp_epochs=150):
    r, rs = ridge_cv(X, y, folds, nC)
    m, ms = mlp_cv(X, y, folds, nC, epochs=mlp_epochs)
    return {"ridge": round(r, 4), "ridge_std": round(rs, 4),
            "mlp": round(m, 4), "mlp_std": round(ms, 4), "dim": int(X.shape[1])}
