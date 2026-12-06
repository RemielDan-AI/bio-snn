"""优化第 1 步：先验证「网络特征是否真的够用」，再决定下一步是输入还是输出。

两件事：
  A. 读出侧还有多少余量？用同一份特征，比较
       ridge(λ=10) / 2 层 MLP / 最近类均值
     如果 MLP 明显更好 → 读出仍是瓶颈；如果持平 → 特征已饱和。
  B. 输入侧扩带：n_ch 12 → 24（其余用当前最优：N=330、drive2/syn1、STDP A±0.4/0.2）
     如果 24 带明显更好 → 输入是瓶颈，继续扩到 32。

用法：python dev/opt_step1_input_bands.py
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
    return float(np.mean(accs)), float(np.std(accs))


def mlp_cv(X, y, folds, nC, hidden=256, epochs=60):
    accs = []
    for f, (tr, te) in enumerate(folds):
        torch.manual_seed(1000 + f)
        mu, sd = X[tr].mean(0), X[tr].std(0) + 1e-6
        A = torch.tensor((X[tr] - mu) / sd, dtype=torch.float32)
        yt = torch.tensor(y[tr], dtype=torch.long)
        B = torch.tensor((X[te] - mu) / sd, dtype=torch.float32)
        model = nn.Sequential(nn.Linear(A.shape[1], hidden), nn.ReLU(), nn.Dropout(0.3),
                              nn.Linear(hidden, nC))
        opt = torch.optim.Adam(model.parameters(), lr=1e-3, weight_decay=1e-3)
        lossf = nn.CrossEntropyLoss()
        for ep in range(epochs):
            perm = torch.randperm(len(A))
            for i in range(0, len(perm), 128):
                ii = perm[i:i + 128]
                loss = lossf(model(A[ii]), yt[ii])
                opt.zero_grad(set_to_none=True)
                loss.backward()
                opt.step()
        model.eval()
        with torch.no_grad():
            pr = model(B).argmax(1).numpy()
        accs.append(float(np.mean(pr == y[te])))
    return float(np.mean(accs)), float(np.std(accs))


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
    temporal = load_temporal(ESC)["temporal_feats"]
    T = np.array([temporal(w, n_frames=NF) for w in W], dtype=np.float32)

    out = {}
    # A. 读出余量（用已缓存的 1200 神经元特征）
    Xc = np.load(ROOT / "runs" / "feat_core50.npz")["F"]
    r_a, s_a = ridge_cv(Xc, y, folds, nC)
    m_a, s_m = mlp_cv(Xc, y, folds, nC)
    print(f"A 读出余量（缓存特征 1248 维）：ridge {r_a:.3f}±{s_a:.3f}   MLP {m_a:.3f}±{s_m:.3f}")
    out["readout_headroom"] = {"ridge": round(r_a, 4), "mlp": round(m_a, 4),
                               "ridge_std": round(s_a, 4), "mlp_std": round(s_m, 4)}

    # B. 带数 12 vs 24
    for n_ch in (12, 24):
        t0 = time.time()
        net = FastSTDPNet(n=N, n_ch=n_ch, L=L, a_plus=AP)
        F = np.array([run_stdp(net, w, DG, SG, AP, AM)[0] for w in W], dtype=np.float32)
        X = np.hstack([F, T])
        acc, std = ridge_cv(X, y, folds, nC)
        out[f"bands{n_ch}"] = {"acc": round(acc, 4), "std": round(std, 4),
                               "dim": int(X.shape[1]), "secs": round(time.time() - t0, 0)}
        print(f"B n_ch={n_ch:2d}  维度 {X.shape[1]:4d}  ridge {acc:.3f} ± {std:.3f}  "
              f"({out[f'bands{n_ch}']['secs']:.0f}s)")

    (ROOT / "runs" / "opt_step1.json").write_text(
        json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print("\n→ runs/opt_step1.json")


if __name__ == "__main__":
    main()
