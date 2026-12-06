"""逐帧特征：不再把 40 帧的发放累加成 1200 维，而是保留 (帧 × 频带) 的时间结构。

三种特征：
  totals   现在的做法：整段累加计数（1200 维）+ 48 维时间特征
  frames   逐帧逐频带计数（40 帧 × 12 带 = 480 维）
  combo    frames + totals（480 + 1200 = 1680 维）

电场统一用 0.5（上一轮的最优）。评估：单标签 5 折准确率 + 混合 K=1..4 的 F1。

用法：python dev/exp_frame_features.py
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
FIELD = 0.5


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


def make_class(Net):
    class NetFrames(Net):
        def run_totals(self, wav):
            env = self.band_energy(wav)
            V = np.zeros(self.n)
            pd = np.zeros(self.n)
            c = np.zeros(self.n, int)
            for t in range(self.nf):
                drive = env[t][self.ch]
                for _ in range(30):
                    V0 = V.copy()
                    act = (V[self.pre] > 2.0).astype(float)
                    sg = np.where(self.is_e[self.pre], 1.0, -1.0)
                    syn = np.bincount(self.post, weights=self.w * act * sg, minlength=self.n)
                    fld = FIELD * np.bincount(self.f_to,
                                              weights=pd[self.f_from] * self.f_decay,
                                              minlength=self.n)
                    V += (1.0 / self.tau_m) * (drive * 5.0 + syn * 0.05 + fld - V) - 0.01
                    spk = V > 2.0
                    V[spk] = 0.0
                    pd[:] = np.abs(V - V0)
                    c += spk.astype(int)
            return c

        def run_frames(self, wav):
            env = self.band_energy(wav)
            V = np.zeros(self.n)
            pd = np.zeros(self.n)
            out = np.zeros((self.nf, self.nch), dtype=np.float32)
            for t in range(self.nf):
                drive = env[t][self.ch]
                cnt = np.zeros(self.n)
                for _ in range(30):
                    V0 = V.copy()
                    act = (V[self.pre] > 2.0).astype(float)
                    sg = np.where(self.is_e[self.pre], 1.0, -1.0)
                    syn = np.bincount(self.post, weights=self.w * act * sg, minlength=self.n)
                    fld = FIELD * np.bincount(self.f_to,
                                              weights=pd[self.f_from] * self.f_decay,
                                              minlength=self.n)
                    V += (1.0 / self.tau_m) * (drive * 5.0 + syn * 0.05 + fld - V) - 0.01
                    spk = V > 2.0
                    V[spk] = 0.0
                    pd[:] = np.abs(V - V0)
                    cnt += spk
                out[t] = np.bincount(self.ch, weights=cnt, minlength=self.nch)
            return out

    return NetFrames


def train_eval(F, Y, folds):
    accs, f1s = [], defaultdict(list)
    for tr, te, mixes in folds:
        torch.manual_seed(1000)
        mu, sd = F[tr].mean(0), F[tr].std(0) + 1e-6
        A = torch.tensor((F[tr] - mu) / sd, dtype=torch.float32)
        yt = torch.tensor(Y[tr], dtype=torch.float32)
        model = nn.Sequential(nn.Linear(A.shape[1], 128), nn.ReLU(), nn.Dropout(0.2),
                              nn.Linear(128, Y.shape[1]))
        opt = torch.optim.Adam(model.parameters(), lr=1e-3, weight_decay=1e-4)
        lossf = nn.BCEWithLogitsLoss()
        for _ in range(200):
            perm = torch.randperm(len(A))
            for i in range(0, len(perm), 64):
                ii = perm[i:i + 64]
                loss = lossf(model(A[ii]), yt[ii])
                opt.zero_grad(set_to_none=True)
                loss.backward()
                opt.step()
        model.eval()
        with torch.no_grad():
            p = torch.sigmoid(model(torch.tensor((F[te] - mu) / sd,
                                                 dtype=torch.float32))).argmax(1).numpy()
        accs.append(float(np.mean(p == Y[te].argmax(1))))
        for K, (Fm, Tm) in mixes.items():
            with torch.no_grad():
                pm = (torch.sigmoid(model(torch.tensor((Fm - mu) / sd,
                                                       dtype=torch.float32))).numpy() > 0.5)
            tp = (pm & Tm).sum()
            fp = (pm & ~Tm).sum()
            fn = (~pm & Tm).sum()
            f1s[K].append(2 * tp / max(2 * tp + fp + fn, 1))
    return float(np.mean(accs)), {K: float(np.mean(v)) for K, v in f1s.items()}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=1)
    args = ap.parse_args()

    import csv
    rows = list(csv.DictReader(open(ESC / "meta" / "esc50.csv", encoding="utf-8")))
    esc = {c: [ESC / "audio" / r["filename"] for r in rows if r["category"] == c]
           for c in CLASSES}
    W = [load_wav(p) for c in CLASSES for p in esc[c]]
    y = np.array([i for i, c in enumerate(CLASSES) for _ in esc[c]])
    ns = load_snn(ESC)
    Net, temporal = ns["Net"], load_temporal(ESC)["temporal_feats"]

    idx = np.random.default_rng(42).permutation(len(W))
    parts = np.array_split(idx, 5)
    rng = np.random.default_rng(0)
    mix_wavs = []
    for f in range(5):
        pool = defaultdict(list)
        for i in parts[f]:
            pool[y[i]].append(W[i])
        per_K = {}
        for K in (1, 2, 3, 4):
            mw, tm = [], []
            for _ in range(80):
                cs = rng.choice(len(CLASSES), K, replace=False)
                mw.append(mix([pool[c][rng.integers(len(pool[c]))] for c in cs]) if K > 1
                          else pool[cs[0]][rng.integers(len(pool[cs[0]]))])
                lab = np.zeros(len(CLASSES), dtype=bool)
                lab[cs] = True
                tm.append(lab)
            per_K[K] = (mw, np.array(tm))
        mix_wavs.append(per_K)

    net = make_class(Net)(n_frames=40, tau_m=20.0, seed=args.seed)

    def features(w, mode):
        tot = net.run_totals(w)
        if mode == "totals":
            return np.concatenate([tot, temporal(w, n_frames=40)])
        fr = net.run_frames(w).ravel()
        if mode == "frames":
            return fr
        return np.concatenate([fr, tot, temporal(w, n_frames=40)])

    out = {}
    for mode in ("totals", "frames", "combo"):
        t0 = time.time()
        F = np.array([features(w, mode) for w in W])
        folds = []
        for f in range(5):
            tr = np.concatenate([parts[j] for j in range(5) if j != f])
            mixes = {}
            for K, (mw, tm) in mix_wavs[f].items():
                mixes[K] = (np.array([features(w, mode) for w in mw]), tm)
            folds.append((tr, parts[f], mixes))
        acc, f1 = train_eval(F, np.eye(len(CLASSES), dtype=np.float32)[y], folds)
        print(f"{mode:7s} 维度 {F.shape[1]:5d}  单标签 {acc:.3f}  " +
              "  ".join(f"K={K}:{v:.3f}" for K, v in sorted(f1.items())) +
              f"  ({time.time()-t0:.0f}s)")
        out[mode] = {"dim": int(F.shape[1]), "acc": round(acc, 4),
                     "mix_f1": {str(k): round(v, 4) for k, v in f1.items()}}

    (ROOT / "runs" / "frame_features.json").write_text(
        json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print("\n→ runs/frame_features.json")


if __name__ == "__main__":
    main()
