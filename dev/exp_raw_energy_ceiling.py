"""关键对照：不做 SNN，直接把「频带能量矩阵」喂给读出层，能到多少？

如果这个数字 ≈ SNN 的 0.50，说明网络没有增加信息，
天花板来自「频带能量」这个统计量本身，而不是神经元数/维度/样本数。

测三档（官方 5 折、MLP-512、BCE pos_weight=20）：
  能量矩阵 8×40  = 320 维
  能量矩阵 12×40 = 480 维
  能量矩阵 24×40 = 960 维
另外对照：
  SNN 特征（8 带，330 计数 + 48 时间）  = 0.4995（已知）

用法：python dev/exp_raw_energy_ceiling.py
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
from official_eval import load_esc, official_folds  # noqa: E402
from exp_fullband import NetBand, load_wav_sr  # noqa: E402

ESC = ROOT.parent / "audio-cnn" / "data" / "ESC-50-master"
SR, N, L = 8000, 330, (330 / 1200.0) ** (1 / 3)
POS_W = 20.0


def mlp_cv(X, y, folds, nC, epochs=200, hidden=512):
    accs = []
    for f, (tr, te) in enumerate(folds):
        torch.manual_seed(1000 + f)
        mu, sd = X[tr].mean(0), X[tr].std(0) + 1e-6
        A = torch.tensor((X[tr] - mu) / sd, dtype=torch.float32)
        yt = torch.tensor(y[tr])
        B = torch.tensor((X[te] - mu) / sd, dtype=torch.float32)
        m = nn.Sequential(nn.Linear(A.shape[1], hidden), nn.ReLU(), nn.Dropout(0.3),
                          nn.Linear(hidden, nC))
        opt = torch.optim.Adam(m.parameters(), lr=1e-3, weight_decay=1e-3)
        sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
        Y = np.eye(nC, dtype=np.float32)[y[tr]]
        Yt = torch.tensor(Y)
        pw = torch.tensor([POS_W] * nC)
        for ep in range(epochs):
            perm = torch.randperm(len(A))
            for i in range(0, len(perm), 128):
                ii = perm[i:i + 128]
                loss = nn.functional.binary_cross_entropy_with_logits(m(A[ii]), Yt[ii], pos_weight=pw)
                opt.zero_grad(set_to_none=True)
                loss.backward()
                opt.step()
            sch.step()
        m.eval()
        with torch.no_grad():
            pr = m(B).argmax(1).numpy()
        accs.append(float(np.mean(pr == y[te])))
    return float(np.mean(accs)), float(np.std(accs))


def main() -> None:
    classes, y, fold_of = load_esc(ESC / "meta" / "esc50.csv")
    folds = official_folds(fold_of)
    nC = len(classes)
    import csv
    rows = list(csv.DictReader(open(ESC / "meta" / "esc50.csv", encoding="utf-8")))
    by = defaultdict(list)
    for r in rows:
        by[r["category"]].append(ESC / "audio" / r["filename"])
    paths = [p for c in classes for p in by[c]]
    W = [load_wav_sr(p, SR) for p in paths]

    out = {}
    for nch in (8, 12, 24):
        t0 = time.time()
        net = NetBand(n=N, n_ch=nch, L=L, seed=1, sr=SR, fmin=100, fmax=3500)
        E = np.array([net.band_energy(w).ravel() for w in W], dtype=np.float32)
        a, s = mlp_cv(E, y, folds, nC)
        out[nch] = {"dim": int(E.shape[1]), "acc": round(a, 4), "std": round(s, 4)}
        print(f"原始能量矩阵 {nch:2d} 带 × 40 帧 = {E.shape[1]:4d} 维   MLP {a:.3f} ± {s:.3f}  "
              f"（提取 {time.time()-t0:.0f}s）")

    out["snn_8band"] = {"acc": 0.4995, "note": "330 计数 + 48 时间，已知"}
    print(f"\nSNN 特征（8 带 + STDP）         MLP 0.4995")
    print("\n→ runs/raw_energy_ceiling.json")
    (ROOT / "runs" / "raw_energy_ceiling.json").write_text(
        json.dumps({str(k): v for k, v in out.items()}, ensure_ascii=False, indent=2),
        encoding="utf-8")


if __name__ == "__main__":
    main()
