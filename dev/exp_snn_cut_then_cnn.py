"""在「SNN 式的 330 份切割」上再做「CNN 式的局部切割」会怎样？

第一步（SNN 式）：把 5 秒信号按 330 个对数频率拆成 330 条分量
                  → 40 帧 × 330 频率 的矩阵（每格 125 ms）
第二步（CNN 式）：在这张图上做局部卷积（相邻频率、相邻时间一起看）

三个对照（官方 5 折）：
  A  频率有序 + 2D CNN
  B  频率随机打乱 + 2D CNN   （破坏局部性）
  C  帧平均 + 1D CNN         （只看频谱形状）

用法：python dev/exp_snn_cut_then_cnn.py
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
from exp_fullband import load_wav_sr  # noqa: E402

ESC = ROOT.parent / "audio-cnn" / "data" / "ESC-50-master"
SR, NF, NB = 8000, 40, 330
FREQS = np.geomspace(100, 3500, NB)


def spectrum(wav, nf=NF):
    seg = len(wav) // nf
    out = np.zeros((nf, NB), dtype=np.float32)
    for t in range(nf):
        x = wav[t * seg:(t + 1) * seg]
        X = np.abs(np.fft.rfft(x * np.hanning(len(x))))
        f = np.fft.rfftfreq(len(x), 1 / SR)
        idx = np.clip(np.searchsorted(f, FREQS), 0, len(f) - 1)
        out[t] = X[idx]
    return np.log1p(out * 100)


class Conv2D(nn.Module):
    def __init__(self, n_cls=50):
        super().__init__()
        self.f = nn.Sequential(
            nn.Conv2d(1, 16, 3, padding=1), nn.BatchNorm2d(16), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(16, 32, 3, padding=1), nn.BatchNorm2d(32), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(32, 64, 3, padding=1), nn.BatchNorm2d(64), nn.ReLU(),
            nn.AdaptiveAvgPool2d(1))
        self.h = nn.Sequential(nn.Flatten(), nn.Dropout(0.3), nn.Linear(64, n_cls))

    def forward(self, x):
        return self.h(self.f(x))


class Conv1D(nn.Module):
    def __init__(self, n_cls=50):
        super().__init__()
        self.f = nn.Sequential(
            nn.Conv1d(1, 32, 5, padding=2), nn.BatchNorm1d(32), nn.ReLU(), nn.MaxPool1d(2),
            nn.Conv1d(32, 64, 5, padding=2), nn.BatchNorm1d(64), nn.ReLU(), nn.MaxPool1d(2),
            nn.Conv1d(64, 128, 5, padding=2), nn.BatchNorm1d(128), nn.ReLU(),
            nn.AdaptiveAvgPool1d(1))
        self.h = nn.Sequential(nn.Flatten(), nn.Dropout(0.3), nn.Linear(128, n_cls))

    def forward(self, x):
        return self.h(self.f(x))


def train_cv(model_fn, X, y, folds, nC, epochs=12, is2d=True):
    Xt = torch.tensor(X[:, None, :, :] if is2d else X[:, None, :], dtype=torch.float32)
    mu, sd = Xt.mean(), Xt.std()
    Xt = (Xt - mu) / (sd + 1e-6)
    yt = torch.tensor(y)
    accs = []
    for f, (tr, te) in enumerate(folds):
        torch.manual_seed(1000 + f)
        m = model_fn()
        opt = torch.optim.Adam(m.parameters(), lr=1e-3, weight_decay=1e-4)
        sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
        lf = nn.CrossEntropyLoss(label_smoothing=0.05)
        for ep in range(epochs):
            perm = torch.randperm(len(tr))
            for i in range(0, len(perm), 64):
                ii = tr[perm[i:i + 64]]
                loss = lf(m(Xt[ii]), yt[ii])
                opt.zero_grad(set_to_none=True)
                loss.backward()
                opt.step()
            sch.step()
        m.eval()
        with torch.no_grad():
            pr = m(Xt[te]).argmax(1).numpy()
        accs.append(float(np.mean(pr == y[te])))
    return float(np.mean(accs)), float(np.std(accs))


def main() -> None:
    classes, y, fold_of = load_esc(ESC / "meta" / "esc50.csv")
    folds = official_folds(fold_of)
    nC = len(classes)
    import csv
    rows = list(csv.DictReader(open(ESC / "meta" / "esc50.csv", encoding="utf-8")))
    by = {}
    for r in rows:
        by.setdefault(r["category"], []).append(ESC / "audio" / r["filename"])
    paths = [p for c in classes for p in by[c]]
    W = [load_wav_sr(p, SR) for p in paths]

    cache = ROOT / "runs" / "feat_330spec.npz"
    if cache.exists():
        S = np.load(cache)["S"]
    else:
        t0 = time.time()
        S = np.array([spectrum(w) for w in W], dtype=np.float32)
        np.savez_compressed(cache, S=S)
        print(f"330 频率谱提取完成 {S.shape} ({time.time()-t0:.0f}s)")

    rng = np.random.default_rng(11)
    perm = rng.permutation(NB)
    out = {}

    t0 = time.time()
    a, sa = train_cv(lambda: Conv2D(nC), S, y, folds, nC, 12, True)
    out["A_ordered_2dcnn"] = round(a, 4)
    print(f"A 频率有序 + 2D CNN   {a:.3f} ± {sa:.3f}  ({time.time()-t0:.0f}s)")

    t0 = time.time()
    b, sb = train_cv(lambda: Conv2D(nC), S[:, :, perm], y, folds, nC, 12, True)
    out["B_shuffled_2dcnn"] = round(b, 4)
    print(f"B 频率打乱 + 2D CNN   {b:.3f} ± {sb:.3f}  ({time.time()-t0:.0f}s)")

    t0 = time.time()
    c, sc = train_cv(lambda: Conv1D(nC), S.mean(1), y, folds, nC, 12, False)
    out["C_frameavg_1dcnn"] = round(c, 4)
    print(f"C 帧平均 + 1D CNN     {c:.3f} ± {sc:.3f}  ({time.time()-t0:.0f}s)")

    out["ref_mel_cnn"] = 0.619
    out["ref_energy_cnn"] = 0.564
    (ROOT / "runs" / "snn_cut_then_cnn.json").write_text(
        json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print("→ runs/snn_cut_then_cnn.json")


if __name__ == "__main__":
    main()
