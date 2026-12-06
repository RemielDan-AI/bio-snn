"""实时读出的加强版：把 48 维时间特征改成**增量统计**，任意时刻都能算。

之前的问题：48 维时间特征（均值/变异/范围/自相关峰）是整段 5 秒的统计，
所以在 0.62 / 1.25 / 2.5 秒时用不了 —— 只有 0.294 的实时上限。

本实验：把这四个统计量改成「到当前帧为止」的累计版本（完全可增量计算），
然后在不同窗口读出，看实时准确率能到多少。

对照：
  线性类神经元（仅计数）        0.239 @5s
  MLP（仅计数）                 0.294 @5s
  MLP（计数 + 整段时间特征）     0.496 @5s  ← 之前的非实时上界

用法：python dev/exp_realtime_temporal.py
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
from exp_fullband import load_wav_sr  # noqa: E402

ESC = ROOT.parent / "audio-cnn" / "data" / "ESC-50-master"
SR, NF, NB = 8000, 40, 12
FRACS = (0.125, 0.25, 0.5, 0.75, 1.0)


def frame_band_energy(wav, nf=NF, nb=NB):
    """复刻 temporal_features.py 的逐帧 12 带能量（0–4 kHz，FFT 幅度均值）。"""
    seg = len(wav) // nf
    bw = (SR / 2) / nb
    env = np.zeros((nf, nb), dtype=np.float32)
    for t in range(nf):
        x = wav[t * seg:(t + 1) * seg]
        if len(x) < 16:
            x = np.pad(x, (0, 16 - len(x)))
        spec = np.abs(np.fft.rfft(x))
        f = np.fft.rfftfreq(len(x), 1.0 / SR)
        for i in range(nb):
            m = (f >= i * bw) & (f < (i + 1) * bw)
            env[t, i] = spec[m].mean() if m.any() else 0
    return np.log1p(env)


def temporal_incremental(env, nf):
    """用前 nf 帧算 48 维统计（与整段版同定义，只是窗口截断）。"""
    e = env[:nf]
    out = []
    for i in range(e.shape[1]):
        v = e[:, i]
        mu = v.mean()
        sd = v.std()
        cv = sd / (mu + 1e-6)
        rng = v.max() - v.min()
        s = v - v.mean()
        if len(s) > 2:
            ac = np.correlate(s, s, "full")[len(s) - 1:]
            ac = ac / (ac[0] + 1e-9)
            peak = ac[1:10].max() if len(ac) > 10 else 0.0
        else:
            peak = 0.0
        out.extend([mu, cv, rng, peak])
    return np.array(out, dtype=np.float32)


def mlp_cv(X, y, folds, nC, epochs=120, hidden=256):
    accs = []
    for tr, te in folds:
        torch.manual_seed(1000)
        mu, sd = X[tr].mean(0), X[tr].std(0) + 1e-6
        A = torch.tensor((X[tr] - mu) / sd, dtype=torch.float32)
        B = torch.tensor((X[te] - mu) / sd, dtype=torch.float32)
        yt = torch.tensor(y[tr])
        m = nn.Sequential(nn.Linear(A.shape[1], hidden), nn.ReLU(), nn.Dropout(0.3),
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

    cache = ROOT / "runs" / "feat_frame_env12.npy"
    if cache.exists():
        ENV = np.load(cache)
    else:
        t0 = time.time()
        ENV = np.array([frame_band_energy(w) for w in W], dtype=np.float32)
        np.save(cache, ENV)
        print(f"逐帧 12 带能量 {ENV.shape} ({time.time()-t0:.0f}s)")

    PF = np.load(ROOT / "runs" / "feat_perframe.npy")     # (2000, 40, 330)
    out = {}
    print(f"{'窗口':>10s} {'MLP(计数+增量时间)':>18s}")
    for frac in FRACS:
        nf = max(1, int(round(NF * frac)))
        Xc = PF[:, :nf].sum(1)
        Xi = np.array([temporal_incremental(ENV[i], nf) for i in range(len(ENV))])
        X = np.hstack([Xc, Xi])
        a, s = mlp_cv(X, y, folds, nC)
        out[f"{frac:.3f}"] = {"sec": round(5 * frac, 2), "acc": round(a, 4), "std": round(s, 4)}
        print(f"{5*frac:8.2f} 秒 {a:18.3f} ± {s:.3f}")

    (ROOT / "runs" / "realtime_temporal.json").write_text(
        json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print("\n→ runs/realtime_temporal.json")


if __name__ == "__main__":
    main()
