"""读出层调优：基于特征卡片（raw 最优、100% 维度有效、有效秩~2、两块互补）。

用缓存的 runs/feat_best330.npz（378 维，N=330 + STDP 配置），扫以下读出变体：
  base      MLP-512, 100 ep, lr 1e-3, dropout 0.3           （当前 0.561）
  ep200     200 epoch
  ls0.1     标签平滑 0.1
  mixup     特征 mixup（α=0.2）
  coslr     余弦学习率
  bn        输入 BatchNorm
  wide1024  h=1024, 200 ep

用法：python dev/tune_readout.py
"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

ROOT = Path(__file__).resolve().parent.parent


def train_eval(X, y, folds, nC, hidden=512, epochs=100, dropout=0.3, lr=1e-3,
               label_smooth=0.0, mixup=0.0, coslr=False, use_bn=False):
    accs = []
    for f, (tr, te) in enumerate(folds):
        torch.manual_seed(1000 + f)
        mu, sd = X[tr].mean(0), X[tr].std(0) + 1e-6
        A = torch.tensor((X[tr] - mu) / sd, dtype=torch.float32)
        yt = torch.tensor(y[tr])
        B = torch.tensor((X[te] - mu) / sd, dtype=torch.float32)
        mods = []
        if use_bn:
            mods.append(nn.BatchNorm1d(A.shape[1]))
        mods += [nn.Linear(A.shape[1], hidden), nn.ReLU(), nn.Dropout(dropout),
                 nn.Linear(hidden, nC)]
        m = nn.Sequential(*mods)
        opt = torch.optim.Adam(m.parameters(), lr=lr, weight_decay=1e-3)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs) if coslr else None
        lf = nn.CrossEntropyLoss(label_smoothing=label_smooth)
        for ep in range(epochs):
            perm = torch.randperm(len(A))
            for i in range(0, len(perm), 128):
                ii = perm[i:i + 128]
                xb, yb = A[ii], yt[ii]
                if mixup > 0:
                    lam = float(np.random.beta(mixup, mixup))
                    idx2 = torch.randperm(len(xb))
                    xb = lam * xb + (1 - lam) * xb[idx2]
                    out = m(xb)
                    loss = lam * lf(out, yb) + (1 - lam) * lf(out, yb[idx2])
                else:
                    loss = lf(m(xb), yb)
                opt.zero_grad(set_to_none=True)
                loss.backward()
                opt.step()
            if sched is not None:
                sched.step()
        m.eval()
        with torch.no_grad():
            pr = m(B).argmax(1).numpy()
        accs.append(float(np.mean(pr == y[te])))
    return float(np.mean(accs)), float(np.std(accs))


def main() -> None:
    d = np.load(ROOT / "runs" / "feat_best330.npz")
    X, y = d["X"], d["y"]
    nC = len(np.unique(y))
    idx = np.random.default_rng(42).permutation(len(y))
    parts = np.array_split(idx, 5)
    folds = [(np.concatenate([parts[j] for j in range(5) if j != f]), parts[f]) for f in range(5)]

    cfgs = [
        ("base", dict()),
        ("ep200", dict(epochs=200)),
        ("ls0.1", dict(label_smooth=0.1)),
        ("mixup0.2", dict(mixup=0.2)),
        ("coslr", dict(coslr=True, epochs=200)),
        ("bn", dict(use_bn=True)),
        ("wide1024_ep200", dict(hidden=1024, epochs=200)),
    ]
    out = {}
    print(f"{'配置':16s} {'准确率':>14s}")
    for name, kw in cfgs:
        a, s = train_eval(X, y, folds, nC, **kw)
        out[name] = {"acc": round(a, 4), "std": round(s, 4)}
        print(f"{name:16s} {a:.3f} ± {s:.3f}")

    best = max(out.items(), key=lambda kv: kv[1]["acc"])
    print(f"\n最佳：{best[0]} → {best[1]['acc']:.3f}")
    (ROOT / "runs" / "tune_readout.json").write_text(
        json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print("→ runs/tune_readout.json")


if __name__ == "__main__":
    main()
