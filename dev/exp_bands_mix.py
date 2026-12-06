"""最后的旋钮：频带数对混合任务有没有帮助（单向扫描 n_ch）。

之前 exp_resolution 只测了单标签（12→32 带 +0.7）；这里测混合 K=2。
固定：field 0.5、n_frames 40、totals 特征 + 48 维时间特征。
配置：n_ch ∈ {12, 24, 32}

用法：python dev/exp_bands_mix.py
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
    class N(Net):
        def run(self, wav):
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
                    fld = FIELD * np.bincount(self.f_to, weights=pd[self.f_from] * self.f_decay,
                                              minlength=self.n)
                    V += (1.0 / self.tau_m) * (drive * 5.0 + syn * 0.05 + fld - V) - 0.01
                    spk = V > 2.0
                    V[spk] = 0.0
                    pd[:] = np.abs(V - V0)
                    c += spk.astype(int)
            return c

    return N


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
    mixes_by_fold = []
    for f in range(5):
        pool = defaultdict(list)
        for i in parts[f]:
            pool[y[i]].append(W[i])
        mw, tm = [], []
        for _ in range(80):
            cs = rng.choice(len(CLASSES), 2, replace=False)
            mw.append(mix([pool[c][rng.integers(len(pool[c]))] for c in cs]))
            lab = np.zeros(len(CLASSES), dtype=bool)
            lab[cs] = True
            tm.append(lab)
        mixes_by_fold.append((mw, np.array(tm)))

    out = {}
    for n_ch in (12, 24, 32):
        t0 = time.time()
        net = make_class(Net)(n_ch=n_ch, n_frames=40, tau_m=20.0, seed=args.seed)

        def feats(w):
            return np.concatenate([net.run(w), temporal(w, n_frames=40)])

        F = np.array([feats(w) for w in W])
        accs, mixf1 = [], []
        for f in range(5):
            tr = np.concatenate([parts[j] for j in range(5) if j != f])
            torch.manual_seed(1000)
            mu, sd = F[tr].mean(0), F[tr].std(0) + 1e-6
            A = torch.tensor((F[tr] - mu) / sd, dtype=torch.float32)
            Y = np.eye(len(CLASSES), dtype=np.float32)[y[tr]]
            yt = torch.tensor(Y)
            model = nn.Sequential(nn.Linear(A.shape[1], 128), nn.ReLU(), nn.Dropout(0.2),
                                  nn.Linear(128, len(CLASSES)))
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
                p = torch.sigmoid(model(torch.tensor((F[parts[f]] - mu) / sd,
                                                     dtype=torch.float32))).argmax(1).numpy()
                mw, tm = mixes_by_fold[f]
                Fm = np.array([feats(w) for w in mw])
                pm = (torch.sigmoid(model(torch.tensor((Fm - mu) / sd,
                                                       dtype=torch.float32))).numpy() > 0.5)
            accs.append(float(np.mean(p == y[parts[f]])))
            tp = (pm & tm).sum()
            fp = (pm & ~tm).sum()
            fn = (~pm & tm).sum()
            mixf1.append(2 * tp / max(2 * tp + fp + fn, 1))
        print(f"n_ch={n_ch:3d}  单标签 {np.mean(accs):.3f}  混合K=2 F1 {np.mean(mixf1):.3f}  "
              f"({time.time()-t0:.0f}s)")
        out[f"ch{n_ch}"] = {"acc": round(float(np.mean(accs)), 4),
                            "mix_f1": round(float(np.mean(mixf1)), 4)}

    (ROOT / "runs" / "bands_mix.json").write_text(
        json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print("\n→ runs/bands_mix.json")


if __name__ == "__main__":
    main()
