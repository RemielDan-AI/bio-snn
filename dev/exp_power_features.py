"""改用「功率（RMS）」而不是「幅度（mean|·|）」：让混合在特征上可加，再看全对率。

背景：幅度包络下，混合 ≈ max(A,B)（相关 0.996），第二源被压掉。
      对不相关声源，功率是**可加**的（E[(a+b)²] = E[a²] + E[b²]）。

本实验：
  1. 验证 RMS 特征下「混合 ≈ 母本之和」（与幅度版对比）
  2. 用 RMS 能量图训练多标签 CNN（干净 + 混合），比较全对率

用法：python dev/exp_power_features.py
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from scipy.signal import butter, filtfilt

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "dev"))
from official_eval import load_esc, official_folds  # noqa: E402
from exp_fullband import load_wav_sr  # noqa: E402
from exp_mixture_hybrid import metrics  # noqa: E402

ESC = ROOT.parent / "audio-cnn" / "data" / "ESC-50-master"
SR, NCH, NF = 8000, 8, 40
FREQS = np.geomspace(100, 3500, NCH)
POS_W = 20.0


def band_power(wav, mode="rms"):
    """mode='rms' 用平方均值（功率）；'amp' 用幅度均值（原实现）。"""
    seg = len(wav) // NF
    env = np.zeros((NF, NCH), dtype=np.float32)
    for c, f0 in enumerate(FREQS):
        lo = max(20.0, f0 * 0.7) / (SR / 2)
        hi = min(SR / 2 - 1, f0 * 1.4) / (SR / 2)
        if lo >= hi:
            continue
        b, a = butter(2, [lo, hi], btype="band")
        f = filtfilt(b, a, wav)
        for t in range(NF):
            s = f[t * seg:(t + 1) * seg]
            if len(s) == 0:
                continue
            env[t, c] = (s ** 2).mean() if mode == "rms" else np.abs(s).mean()
    return np.log1p(env * 100)


class CNN(nn.Module):
    def __init__(self, n_cls=50):
        super().__init__()
        self.f = nn.Sequential(
            nn.Conv2d(1, 32, 3, padding=1), nn.BatchNorm2d(32), nn.ReLU(), nn.MaxPool2d(2),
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
    import csv
    rows = list(csv.DictReader(open(ESC / "meta" / "esc50.csv", encoding="utf-8")))
    by = {}
    for r in rows:
        by.setdefault(r["category"], []).append(ESC / "audio" / r["filename"])
    paths = [p for c in classes for p in by[c]]
    W = [load_wav_sr(p, SR) for p in paths]

    d = np.load(ROOT / "runs" / "mix_hybrid_folds.npz")
    tri_te = np.load(ROOT / "runs" / "feat_mix_nch8.npz")
    # 用与之前一致的配对（fold 归属）
    Emix_amp, Ymix, pf = d["E"], d["Y"], d["fold"]
    # 重新生成配对：复用 feat_mix_nch8 的 tri/tei 太绕，这里直接用 tri_te 的 pair 索引
    tri, tei = tri_te["tri"], tri_te["tei"]

    def mix_two(a, b):
        n = min(len(a), len(b))
        return a[:n] / (np.sqrt((a[:n] ** 2).mean()) + 1e-9) + \
            b[:n] / (np.sqrt((b[:n] ** 2).mean()) + 1e-9)

    cache = ROOT / "runs" / "power_mix.npz"
    if cache.exists():
        dd = np.load(cache)
        E_clean_rms, Etr_rms, Ete_rms = dd["Ec"], dd["Etr"], dd["Ete"]
        print("复用 RMS 特征")
    else:
        t0 = time.time()
        E_clean_rms = np.array([band_power(w) for w in W], dtype=np.float32)
        Etr_rms = np.array([band_power(mix_two(W[i], W[j])) for i, j in tri], dtype=np.float32)
        Ete_rms = np.array([band_power(mix_two(W[i], W[j])) for i, j in tei], dtype=np.float32)
        np.savez_compressed(cache, Ec=E_clean_rms, Etr=Etr_rms, Ete=Ete_rms)
        print(f"RMS 特征完成 ({time.time()-t0:.0f}s)")

    # 可加性验证：混合 vs 母本之和
    E_clean_amp = np.load(ROOT / "runs" / "feat_energy8.npy") if (ROOT / "runs" / "feat_energy8.npy").exists() else None
    idx = np.arange(0, min(200, len(tei)))
    add=[]
    for k in idx:
        i, j = tei[k]
        s = E_clean_rms[j] + E_clean_rms[i]
        add.append(np.corrcoef(Ete_rms[k].ravel(), s.ravel())[0, 1])
    print(f"RMS 特征下 混合 vs 母本之和 的相关：{np.mean(add):.4f}")

    # 训练多标签 CNN
    ftr = fold_of[tri[:, 0]]
    fte = fold_of[tei[:, 0]]
    srcs = [set(np.where(Ymix[pf == f][i] > 0)[0].tolist())
            for f in range(1, 6) for i in range((pf == f).sum())] if False else None
    # 直接用 tei 的标签（两源）
    Yte_srcs = [set([y[i], y[j]]) for i, j in tei]

    P = []
    t0 = time.time()
    for f, (tr, te) in enumerate(folds):
        use_tr = np.where(fold_of[tri[:, 0]] == f + 1)[0]
        use_te = np.where(fold_of[tei[:, 0]] == f + 1)[0]
        Et = np.vstack([E_clean_rms[tr], Etr_rms[use_tr]])
        Yt = np.vstack([np.eye(nC, dtype=np.float32)[y[tr]],
                        np.eye(nC, dtype=np.float32)[[y[tri[k, 0]] for k in use_tr]]
                        + np.eye(nC, dtype=np.float32)[[y[tri[k, 1]] for k in use_tr]]])
        em, es = Et.mean(), Et.std()
        Em = torch.tensor((Et - em) / (es + 1e-6)).permute(0, 2, 1).unsqueeze(1)
        Ytt = torch.tensor(np.clip(Yt, 0, 1))
        torch.manual_seed(1000 + f)
        m = CNN(nC)
        opt = torch.optim.Adam(m.parameters(), lr=1e-3, weight_decay=1e-4)
        sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=40)
        pw = torch.tensor([POS_W] * nC)
        for ep in range(40):
            perm = torch.randperm(len(Em))
            for i in range(0, len(perm), 64):
                ii = perm[i:i + 64]
                loss = nn.functional.binary_cross_entropy_with_logits(m(Em[ii]), Ytt[ii], pos_weight=pw)
                opt.zero_grad(set_to_none=True)
                loss.backward()
                opt.step()
            sch.step()
        m.eval()
        Ete = torch.tensor((Ete_rms[use_te] - em) / (es + 1e-6)).permute(0, 2, 1).unsqueeze(1)
        with torch.no_grad():
            P.append(torch.sigmoid(m(Ete)).numpy())
    preds = np.vstack(P)
    print(f"训练完成 ({time.time()-t0:.0f}s)")

    out = {"additivity_corr_rms": round(float(np.mean(add)), 4)}
    mx = preds.max(1, keepdims=True)
    for rel in (0.4, 0.5, 0.6, 0.7, 0.8):
        ps = [set(np.where(preds[i] >= rel * mx[i, 0])[0].tolist()) for i in range(len(preds))]
        b, a, f1, sz = metrics(Yte_srcs, ps)
        out[f"rel{rel}"] = {"both": round(b, 3), "any": round(a, 3),
                            "f1": round(f1, 3), "set": round(sz, 2)}
        print(f"rel={rel:.1f}  全对 {b:.3f}  至少一个 {a:.3f}  F1 {f1:.3f}  平均报 {sz:.2f}")

    (ROOT / "runs" / "power_features.json").write_text(
        json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print("\n→ runs/power_features.json")


if __name__ == "__main__":
    main()
