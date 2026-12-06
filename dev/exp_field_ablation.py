"""电场消融：把 run() 里的电场项（fld）调小/关掉，看特征是否恢复区分度。

原网络里：
    V += (1/tau)*(drive*5.0 + syn*0.05 + fld - V) - 0.01
    fld = 2.0 * bincount(f_to, weights=pd[f_from]*f_decay)

其中 fld 的增益是 2.0，而 drive 的增益只有 5.0（且 drive 来自 log1p 的带通能量，量级小）。
假设：**电场项淹没了输入驱动**，导致特征主要反映网络内部动力学、而不是声音本身。

做法：子类化 Net，重写 run()，把 fld 增益作为参数扫 {2.0(原), 0.5, 0.0}，
每个配置测三件事：
  1. 特征塌缩指标（同类/异类余弦、between/within）
  2. 单标签 ESC 五折准确率
  3. 二类混合（K=2）的检出 F1

用法：python dev/exp_field_ablation.py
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


def make_class(Net, field_gain: float):
    class NetAbl(Net):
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
                    fld = field_gain * np.bincount(self.f_to, weights=pd[self.f_from] * self.f_decay,
                                                   minlength=self.n)
                    V += (1.0 / self.tau_m) * (drive * 5.0 + syn * 0.05 + fld - V) - 0.01
                    spk = V > 2.0
                    V[spk] = 0.0
                    pd[:] = np.abs(V - V0)
                    c += spk.astype(int)
            return c

    return NetAbl


def train_eval(F, Y, folds):
    accs, mixf1 = [], []
    for tr, te, Fmix, Tmix in folds:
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
            pm = (torch.sigmoid(model(torch.tensor((Fmix - mu) / sd,
                                                   dtype=torch.float32))).numpy() > 0.5)
        accs.append(float(np.mean(p == Y[te].argmax(1))))
        tp = (pm & Tmix).sum()
        fp = (pm & ~Tmix).sum()
        fn = (~pm & Tmix).sum()
        mixf1.append(2 * tp / max(2 * tp + fp + fn, 1))
    return float(np.mean(accs)), float(np.mean(mixf1))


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
    # 预先固定混合片段（波形），保证各配置用同一批
    mixes_by_fold = []
    for f in range(5):
        te = parts[f]
        pool = defaultdict(list)
        for i in te:
            pool[y[i]].append(W[i])
        Mw, Tm = [], []
        for _ in range(100):
            cs = rng.choice(len(CLASSES), 2, replace=False)
            Mw.append(mix([pool[c][rng.integers(len(pool[c]))] for c in cs]))
            lab = np.zeros(len(CLASSES), dtype=bool)
            lab[cs] = True
            Tm.append(lab)
        mixes_by_fold.append((Mw, np.array(Tm)))

    out = {}
    for gain in (2.0, 0.5, 0.0):
        t0 = time.time()
        net = make_class(Net, gain)(n_frames=40, tau_m=20.0, seed=args.seed)

        def feats(w):
            return np.concatenate([net.run(w), temporal(w, n_frames=40)])

        F = np.array([feats(w) for w in W])
        folds = []
        for f in range(5):
            tr = np.concatenate([parts[j] for j in range(5) if j != f])
            Mw, Tm = mixes_by_fold[f]
            folds.append((tr, parts[f], np.array([feats(w) for w in Mw]), Tm))
        acc, mf1 = train_eval(F, np.eye(len(CLASSES), dtype=np.float32)[y], folds)

        N = F / (np.linalg.norm(F, axis=1, keepdims=True) + 1e-9)
        C = N @ N.T
        same = C[np.equal.outer(y, y) & ~np.eye(len(y), dtype=bool)].mean()
        diff = C[~np.equal.outer(y, y)].mean()
        Fc = F - F.mean(0)
        Fc = Fc / (np.linalg.norm(Fc, axis=1, keepdims=True) + 1e-9)
        s = np.linalg.svd(Fc, compute_uv=False) ** 2
        pc1 = s[0] / s.sum()
        print(f"电场增益 {gain:3.1f}  单标签 {acc:.3f}  混合K=2 F1 {mf1:.3f}  "
              f"同类余弦 {same:.4f} 异类余弦 {diff:.4f} 差 {same-diff:.4f}  PC1 {pc1:.3f}  "
              f"({time.time()-t0:.0f}s)")
        out[f"field{gain}"] = {"acc": round(acc, 4), "mix_f1": round(mf1, 4),
                               "same_cos": round(float(same), 4), "diff_cos": round(float(diff), 4),
                               "pc1": round(float(pc1), 3)}

    (ROOT / "runs" / "field_ablation.json").write_text(
        json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print("\n→ runs/field_ablation.json")


if __name__ == "__main__":
    main()
