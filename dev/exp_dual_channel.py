"""双通道输入：幅度包络 + RMS 能量，同时保留「单源精度」和「混合可加性」。

背景：
  幅度包络 mean|·|  → 混合 ≈ max(A,B)，单源 0.4995，混合全对 0.104
  RMS 能量 mean(·²) → 混合 ≈ A+B（可加），单源 0.472，混合全对 0.214
本实验：把两者拼成 2 通道喂给同一个 CNN，看能否两者兼得。

用法：python dev/exp_dual_channel.py
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "dev"))
from official_eval import load_esc, official_folds  # noqa: E402
from exp_mixture_hybrid import metrics  # noqa: E402

ESC = ROOT.parent / "audio-cnn" / "data" / "ESC-50-master"


class CNN2(nn.Module):
    def __init__(self, n_cls=50, nch=2):
        super().__init__()
        self.f = nn.Sequential(
            nn.Conv2d(nch, 32, 3, padding=1), nn.BatchNorm2d(32), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(32, 64, 3, padding=1), nn.BatchNorm2d(64), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(64, 128, 3, padding=1), nn.BatchNorm2d(128), nn.ReLU(),
            nn.AdaptiveAvgPool2d(1), nn.Flatten())
        self.h = nn.Sequential(nn.Dropout(0.3), nn.Linear(128, n_cls))

    def forward(self, x):
        return self.h(self.f(x))


def main() -> None:
    classes, y, fold_of = load_esc()
    folds = official_folds(fold_of)
    nC = len(classes)
    d = np.load(ROOT / "runs" / "power_mix.npz")
    Ec_r, Etr_r, Ete_r = d["Ec"], d["Etr"], d["Ete"]
    Ec_a = np.load(ROOT / "runs" / "feat_energy8.npy")
    dm = np.load(ROOT / "runs" / "mix_hybrid_folds.npz")
    Emix_a = dm["E"]
    fm = np.load(ROOT / "runs" / "feat_mix_nch8.npz")
    tri, tei = fm["tri"], fm["tei"]
    # mix_hybrid_folds 的配对顺序与 tri/tei 不同，重新按 tri/tei 计算幅度图
    cache = ROOT / "runs" / "amp_mix_tri.npz"
    if cache.exists():
        Etr_a, Ete_a = np.load(cache)["Etr"], np.load(cache)["Ete"]
    else:
        from exp_power_features import band_power
        from exp_fullband import load_wav_sr
        import csv
        rows = list(csv.DictReader(open(ESC / "meta" / "esc50.csv", encoding="utf-8")))
        by = {}
        for r in rows:
            by.setdefault(r["category"], []).append(ESC / "audio" / r["filename"])
        paths = [p for c in classes for p in by[c]]
        W = [load_wav_sr(p, 8000) for p in paths]

        def mix2(a, b):
            n = min(len(a), len(b))
            return a[:n] / (np.sqrt((a[:n] ** 2).mean()) + 1e-9) + \
                b[:n] / (np.sqrt((b[:n] ** 2).mean()) + 1e-9)
        t0 = time.time()
        Etr_a = np.array([band_power(mix2(W[i], W[j]), "amp") for i, j in tri], dtype=np.float32)
        Ete_a = np.array([band_power(mix2(W[i], W[j]), "amp") for i, j in tei], dtype=np.float32)
        np.savez_compressed(cache, Etr=Etr_a, Ete=Ete_a)
        print(f"幅度混合图重算 ({time.time()-t0:.0f}s)")

    Yte = [set([y[i], y[j]]) for i, j in tei]
    P = []
    t0 = time.time()
    for f, (tr, te) in enumerate(folds):
        use_tr = np.where(fold_of[tri[:, 0]] == f + 1)[0]
        use_te = np.where(fold_of[tei[:, 0]] == f + 1)[0]
        Ya = np.vstack([Ec_a[tr], Etr_a[use_tr]])
        Yr = np.vstack([Ec_r[tr], Etr_r[use_tr]])
        Yt = np.vstack([np.eye(nC, dtype=np.float32)[y[tr]],
                        np.eye(nC, dtype=np.float32)[[y[tri[k, 0]] for k in use_tr]]
                        + np.eye(nC, dtype=np.float32)[[y[tri[k, 1]] for k in use_tr]]])
        am, asd = Ya.mean(), Ya.std()
        rm, rsd = Yr.mean(), Yr.std()
        X = torch.tensor(np.stack([(Ya - am) / (asd + 1e-6), (Yr - rm) / (rsd + 1e-6)], 1),
                         dtype=torch.float32).permute(0, 1, 3, 2)
        Ytt = torch.tensor(np.clip(Yt, 0, 1))
        torch.manual_seed(1000 + f)
        m = CNN2(nC, 2)
        opt = torch.optim.Adam(m.parameters(), lr=1e-3, weight_decay=1e-4)
        sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=40)
        pw = torch.tensor([20.0] * nC)
        for ep in range(40):
            perm = torch.randperm(len(X))
            for i in range(0, len(perm), 64):
                ii = perm[i:i + 64]
                loss = nn.functional.binary_cross_entropy_with_logits(m(X[ii]), Ytt[ii], pos_weight=pw)
                opt.zero_grad(set_to_none=True)
                loss.backward()
                opt.step()
            sch.step()
        m.eval()
        Xte = torch.tensor(np.stack([(Ete_a[use_te] - am) / (asd + 1e-6),
                                     (Ete_r[use_te] - rm) / (rsd + 1e-6)], 1),
                           dtype=torch.float32).permute(0, 1, 3, 2)
        with torch.no_grad():
            P.append(torch.sigmoid(m(Xte)).numpy())
    preds = np.vstack(P)
    mx = preds.max(1, keepdims=True)
    out = {}
    print(f"双通道训练完成 {time.time()-t0:.0f}s")
    for rel in (0.5, 0.6, 0.7, 0.8):
        ps = [set(np.where(preds[i] >= rel * mx[i, 0])[0].tolist()) for i in range(len(preds))]
        b, a, f1, sz = metrics(Yte, ps)
        out[f"rel{rel}"] = {"both": round(b, 3), "any": round(a, 3),
                            "f1": round(f1, 3), "set": round(sz, 2)}
        print(f"rel={rel:.1f}  全对 {b:.3f}  至少一个 {a:.3f}  F1 {f1:.3f}  平均报 {sz:.2f}")
    (ROOT / "runs" / "dual_channel.json").write_text(
        json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
