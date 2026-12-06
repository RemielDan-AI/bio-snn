"""混合任务失败的根因：是「模型没见过混合样本」，还是特征本身分不开？

评估（同一批留出混合片段）：
  A 只用单标签训练（K=1）
  B 单标签 + 合成混合样本训练（K=1,2,3，多热标签，2 倍数据）

如果 B 能救回来 → 问题在训练分布（样本问题）；
如果 B 也救不回来 → 问题在特征/读出层（不是样本问题）。

同时报告「至少命中一个」率，用来区分「漏掉第二个声源」和「两个都判错」。

用法：python dev/exp_mixture_train.py
"""
from __future__ import annotations

import argparse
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
from run_eval import load_snn, load_temporal  # noqa: E402

from scipy.io import wavfile                   # noqa: E402
from scipy.signal import resample_poly         # noqa: E402

ESC = ROOT.parent / "audio-cnn" / "data" / "ESC-50-master"
SR = 8000
CLASSES = ["dog", "rain", "sea_waves", "crying_baby", "clock_tick",
           "sneezing", "rooster", "crackling_fire", "chirping_birds", "thunderstorm"]


def load_wav(p: Path) -> np.ndarray:
    fs, x = wavfile.read(p)
    x = x.astype(np.float32)
    if x.ndim > 1:
        x = x.mean(1)
    if fs != SR:
        g = np.gcd(SR, fs)
        x = resample_poly(x, SR // g, fs // g)
    return x / (np.abs(x).max() + 1e-9)


def mix(wavs):
    n = max(len(w) for w in wavs)
    out = np.zeros(n, dtype=np.float32)
    for w in wavs:
        w = w[:n]
        out[: len(w)] += w / (np.sqrt(np.mean(w ** 2)) + 1e-9)
    return out / (np.abs(out).max() + 1e-9)


def train_model(F, Y, epochs=200):
    torch.manual_seed(1000)
    mu, sd = F.mean(0), F.std(0) + 1e-6
    A = torch.tensor((F - mu) / sd, dtype=torch.float32)
    yt = torch.tensor(Y, dtype=torch.float32)
    model = nn.Sequential(nn.Linear(A.shape[1], 128), nn.ReLU(), nn.Dropout(0.2),
                          nn.Linear(128, Y.shape[1]))
    opt = torch.optim.Adam(model.parameters(), lr=1e-3, weight_decay=1e-4)
    lossf = nn.BCEWithLogitsLoss()
    for _ in range(epochs):
        perm = torch.randperm(len(A))
        for i in range(0, len(perm), 64):
            ii = perm[i:i + 64]
            loss = lossf(model(A[ii]), yt[ii])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
    model.eval()
    return model, mu, sd


def probs(model, mu, sd, F):
    with torch.no_grad():
        return torch.sigmoid(model(torch.tensor((F - mu) / sd,
                                                dtype=torch.float32))).numpy()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--aug-per-clip", type=int, default=2, dest="aug_n")
    args = ap.parse_args()

    import csv
    rows = list(csv.DictReader(open(ESC / "meta" / "esc50.csv", encoding="utf-8")))
    esc = {c: [ESC / "audio" / r["filename"] for r in rows if r["category"] == c]
           for c in CLASSES}
    W = [load_wav(p) for c in CLASSES for p in esc[c]]
    y = np.array([i for i, c in enumerate(CLASSES) for _ in esc[c]])

    ns = load_snn(ESC)
    Net, temporal = ns["Net"], load_temporal(ESC)["temporal_feats"]
    t0 = time.time()
    net = Net(n_frames=40, tau_m=20.0, seed=args.seed)

    def feats(w):
        return np.concatenate([net.run(w), temporal(w, n_frames=40)])

    F = np.array([feats(w) for w in W])
    print(f"单标签特征 {F.shape} 用时 {time.time()-t0:.0f}s")

    rng = np.random.default_rng(0)
    idx = np.random.default_rng(42).permutation(len(W))
    parts = np.array_split(idx, 5)
    Y1 = np.eye(len(CLASSES), dtype=np.float32)[y]

    out = {}
    for name, use_aug in (("single_only", False), ("with_mixtures", True)):
        res = defaultdict(lambda: {"f1": [], "exact": [], "atleast1": []})
        for f in range(5):
            tr = np.concatenate([parts[j] for j in range(5) if j != f])
            te = parts[f]
            Ftr, Ytr = F[tr], Y1[tr]
            if use_aug:
                pool = defaultdict(list)
                for i in tr:
                    pool[y[i]].append(W[i])
                Mw, My = [], []
                for _ in range(len(tr) * args.aug_n):
                    K = rng.integers(1, 4)
                    cs = rng.choice(len(CLASSES), K, replace=False)
                    Mw.append(mix([pool[c][rng.integers(len(pool[c]))] for c in cs]))
                    lab = np.zeros(len(CLASSES), dtype=np.float32)
                    lab[cs] = 1.0
                    My.append(lab)
                Ftr = np.vstack([Ftr, np.array([feats(w) for w in Mw])])
                Ytr = np.vstack([Ytr, np.array(My)])
            model, mu, sd = train_model(Ftr, Ytr)

            pool_te = defaultdict(list)
            for i in te:
                pool_te[y[i]].append(W[i])
            for K in (1, 2, 3, 4):
                n_mix = 100
                mixes, labels = [], []
                for _ in range(n_mix):
                    cs = rng.choice(len(CLASSES), K, replace=False)
                    mixes.append(mix([pool_te[c][rng.integers(len(pool_te[c]))] for c in cs]))
                    lab = np.zeros(len(CLASSES), dtype=bool)
                    lab[cs] = True
                    labels.append(lab)
                P = probs(model, mu, sd, np.array([feats(w) for w in mixes])) > 0.5
                T = np.array(labels)
                tp = (P & T).sum()
                fp = (P & ~T).sum()
                fn = (~P & T).sum()
                f1 = 2 * tp / max(2 * tp + fp + fn, 1)
                exact = np.mean([np.array_equal(p, t) for p, t in zip(P, T)])
                at1 = np.mean([(p & t).any() for p, t in zip(P, T)])
                res[K]["f1"].append(f1)
                res[K]["exact"].append(exact)
                res[K]["atleast1"].append(at1)
        for K in (1, 2, 3, 4):
            r = res[K]
            print(f"{name:14s} K={K}  F1 {np.mean(r['f1']):.3f}  全中 {np.mean(r['exact']):.3f}  "
                  f"至少中一个 {np.mean(r['atleast1']):.3f}")
            out[f"{name}_K{K}"] = {"f1": round(float(np.mean(r["f1"])), 4),
                                   "exact": round(float(np.mean(r["exact"])), 4),
                                   "at_least_1": round(float(np.mean(r["atleast1"])), 4)}

    (ROOT / "runs" / "mixture_train.json").write_text(
        json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print("\n→ runs/mixture_train.json")


if __name__ == "__main__":
    main()
