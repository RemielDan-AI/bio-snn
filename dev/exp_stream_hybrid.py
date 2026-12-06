"""流式版混合系统：第一印象 + 验证，但每个窗口都用「CNN + SNN」双分支。

模型（每个窗口各一个）：
  分支1：8 带 × 窗口帧数的能量图 → 小 CNN → 128 维
  分支2：330 累计发放计数 + 48 增量时间统计 → MLP → 256 维
  拼接 → 256 → 50 类

  A'  前 2.5 秒（帧 0–19）  → 第一印象
  C'  后 2.5 秒（帧 20–39） → 独立验证
  B'  完整 5 秒（帧 0–39）  → 全量判决

决策：support = pB'[A']；support ≥ τ → 确认（输出 A'），否则输出 B'。
同时给出校准前的分布、覆盖率-准确率曲线。

用法：python dev/exp_stream_hybrid.py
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
from exp_verify_second_half import build_features  # noqa: E402
from exp_fullband import NetBand, load_wav_sr  # noqa: E402
from exp_fast_stdp import NF  # noqa: E402

ESC = ROOT.parent / "audio-cnn" / "data" / "ESC-50-master"
SR = 8000


class StreamHybrid(nn.Module):
    def __init__(self, n_frames, n_snn, n_cls=50):
        super().__init__()
        self.cnn = nn.Sequential(
            nn.Conv2d(1, 16, 3, padding=1), nn.BatchNorm2d(16), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(16, 32, 3, padding=1), nn.BatchNorm2d(32), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(32, 64, 3, padding=1), nn.BatchNorm2d(64), nn.ReLU(),
            nn.AdaptiveAvgPool2d(1), nn.Flatten())
        self.mlp = nn.Sequential(nn.Linear(n_snn, 256), nn.ReLU(), nn.Dropout(0.3))
        self.head = nn.Sequential(nn.Linear(64 + 256, 256), nn.ReLU(), nn.Dropout(0.3),
                                  nn.Linear(256, n_cls))

    def forward(self, e, x):
        return self.head(torch.cat([self.cnn(e), self.mlp(x)], 1))


def to_map(E, a, b):
    """(S, frames, 8) 的窗口切片 → (S, 1, 8, nf)。"""
    return torch.tensor(E[:, a:b, :]).permute(0, 2, 1).unsqueeze(1)


def train_eval(E, PF, ENV, y, folds, nC, a, b, epochs=30, seed=0):
    nf = b - a
    Xs = build_features(PF, ENV, a, b)
    Emap = to_map(E, a, b)
    em, es = Emap.mean(), Emap.std()
    Emap = (Emap - em) / (es + 1e-6)
    sm, ss = Xs.mean(0), Xs.std(0) + 1e-6
    Xn = (Xs - sm) / ss
    yt = torch.tensor(y)
    accs, probs = [], np.zeros((len(y), nC), dtype=np.float32)
    for f, (tr, te) in enumerate(folds):
        torch.manual_seed(seed + f)
        m = StreamHybrid(nf, Xs.shape[1], nC)
        opt = torch.optim.Adam(m.parameters(), lr=1e-3, weight_decay=1e-4)
        sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
        lf = nn.CrossEntropyLoss(label_smoothing=0.05)
        A, X = Emap[tr], torch.tensor(Xn[tr], dtype=torch.float32)
        for ep in range(epochs):
            perm = torch.randperm(len(tr))
            for i in range(0, len(perm), 64):
                ii = perm[i:i + 64]
                loss = lf(m(A[ii], X[ii]), yt[tr][ii])
                opt.zero_grad(set_to_none=True)
                loss.backward()
                opt.step()
            sch.step()
        m.eval()
        with torch.no_grad():
            p = torch.softmax(m(Emap[te], torch.tensor(Xn[te], dtype=torch.float32)), 1).numpy()
        probs[te] = p
        accs.append(float(np.mean(p.argmax(1) == y[te])))
    return float(np.mean(accs)), float(np.std(accs)), probs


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

    cache = ROOT / "runs" / "feat_energy8.npy"
    if cache.exists():
        E = np.load(cache)
    else:
        net = NetBand(n=330, n_ch=8, L=(330 / 1200) ** (1 / 3), seed=1, sr=SR, fmin=100, fmax=3500)
        t0 = time.time()
        E = np.array([net.band_energy(load_wav_sr(p, SR)) for p in paths], dtype=np.float32)
        np.save(cache, E)
        print(f"能量图 {E.shape} ({time.time()-t0:.0f}s)")
    PF = np.load(ROOT / "runs" / "feat_perframe.npy")
    ENV = np.load(ROOT / "runs" / "feat_frame_env12.npy")

    t0 = time.time()
    aA, sA, pA = train_eval(E, PF, ENV, y, folds, nC, 0, 20, seed=0)
    aC, sC, pC = train_eval(E, PF, ENV, y, folds, nC, 20, 40, seed=100)
    aB, sB, pB = train_eval(E, PF, ENV, y, folds, nC, 0, 40, seed=200)
    print(f"流式混合：A'(前2.5s) {aA:.3f}  C'(后2.5s) {aC:.3f}  B'(全5s) {aB:.3f}  ({time.time()-t0:.0f}s)")

    kA = pA.argmax(1)
    kB = pB.argmax(1)
    support = pB[np.arange(len(y)), kA]
    correctA = (kA == y).astype(int)
    print(f"「A' 对」比例 {correctA.mean():.3f}")

    out = {"acc_A_2p5s": round(aA, 4), "acc_C": round(aC, 4), "acc_B_5s": round(aB, 4)}
    rows_curve = []
    for tau in np.arange(0.2, 0.96, 0.05):
        ok = support >= tau
        if ok.sum() == 0:
            continue
        pol = np.where(ok, kA, kB)
        rows_curve.append({"tau": round(float(tau), 2), "coverage": round(float(ok.mean()), 3),
                           "acc_confirmed": round(float(np.mean(kA[ok] == y[ok])), 3),
                           "acc_policyB": round(float(np.mean(pol == y)), 3)})
    out["curve"] = rows_curve
    print(f"\n{'τ':>5s} {'覆盖':>6s} {'确认后':>7s} {'整体':>6s}")
    for r in rows_curve:
        if r["coverage"] > 0.2:
            print(f"{r['tau']:5.2f} {r['coverage']:6.3f} {r['acc_confirmed']:7.3f} {r['acc_policyB']:6.3f}")

    (ROOT / "runs" / "stream_hybrid.json").write_text(
        json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print("\n→ runs/stream_hybrid.json")


if __name__ == "__main__":
    main()
