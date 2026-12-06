"""两样本混合题：答对其中一个的准确率是多少？以及它在「抄哪一个父样本」。

对每个混合对 (A, B)：
  pA, pB  分别对单片段 A、B 的预测
  pM      对混合片段的预测（argmax 与各标签独立阈值两种看法都报）

统计：
  恰好对一个 / 两个都对 / 一个都不对
  至少对一个
  pM 是否等于 pA 或 pB（「抄父样本」率）
  pM == pA 的比例 vs pM == pB 的比例（谁更容易被抄）

用法：python dev/exp_mixture_one_of.py
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from collections import Counter, defaultdict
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
    ap.add_argument("--pairs", type=int, default=100)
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
    net = make_class(Net)(n_frames=40, tau_m=20.0, seed=args.seed)

    def feats(w):
        return np.concatenate([net.run(w), temporal(w, n_frames=40)])

    t0 = time.time()
    F = np.array([feats(w) for w in W])
    print(f"单标签特征 {F.shape} ({time.time()-t0:.0f}s)")

    idx = np.random.default_rng(42).permutation(len(W))
    parts = np.array_split(idx, 5)
    rng = np.random.default_rng(0)

    tot = Counter()
    copy_a = copy_b = copied = 0
    single_correct_a = single_correct_b = 0
    per_true = defaultdict(lambda: [0, 0])
    for f in range(5):
        tr = np.concatenate([parts[j] for j in range(5) if j != f])
        te = parts[f]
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

        def pred(Fx):
            with torch.no_grad():
                return torch.sigmoid(model(torch.tensor((Fx - mu) / sd,
                                                        dtype=torch.float32))).argmax(1).numpy()

        pool = defaultdict(list)
        for i in te:
            pool[y[i]].append(i)
        pairsA, pairsB, mixes, trueA, trueB = [], [], [], [], []
        for _ in range(args.pairs):
            ca, cb = rng.choice(len(CLASSES), 2, replace=False)
            ia = pool[ca][rng.integers(len(pool[ca]))]
            ib = pool[cb][rng.integers(len(pool[cb]))]
            pairsA.append(ia)
            pairsB.append(ib)
            mixes.append(mix([W[ia], W[ib]]))
            trueA.append(ca)
            trueB.append(cb)
        pA = pred(F[pairsA])
        pB = pred(F[pairsB])
        pM = pred(np.array([feats(w) for w in mixes]))
        for a, b, pm, ta, tb in zip(pA, pB, pM, trueA, trueB):
            okA, okB = pm == ta, pm == tb
            n_ok = int(okA) + int(okB)
            tot["both" if n_ok == 2 else ("one" if n_ok == 1 else "none")] += 1
            copied += int(pm in (a, b))
            copy_a += int(pm == a and pm != b)
            copy_b += int(pm == b and pm != a)
            single_correct_a += int(a == ta)
            single_correct_b += int(b == tb)
            per_true[ta][1] += 1
            per_true[ta][0] += int(okA)

    n = sum(tot.values())
    print(f"\n两样本混合（{n} 题）：")
    print(f"  两个都对 {tot['both']/n:.3f}   恰好对一个 {tot['one']/n:.3f}   "
          f"一个都不对 {tot['none']/n:.3f}")
    print(f"  **至少答对一个 { (tot['both']+tot['one'])/n:.3f}**")
    print(f"  混合预测抄了某个父样本 {copied/n:.3f}（抄 A {copy_a/n:.3f} / 抄 B {copy_b/n:.3f}）")
    print(f"  父样本单片段本身的准确率：A {single_correct_a/n:.3f}  B {single_correct_b/n:.3f}")
    worst = sorted(((c, h / t) for c, (h, t) in per_true.items()), key=lambda kv: kv[1])[:5]
    print("  按真实类别看「至少对这个」最差 5 类：", ", ".join(f"{CLASSES[c]} {v:.2f}"
                                                         for c, v in worst))

    out = ROOT / "runs" / "mixture_one_of.json"
    out.write_text(json.dumps({
        "n": n, "both": tot["both"] / n, "one": tot["one"] / n, "none": tot["none"] / n,
        "at_least_one": (tot["both"] + tot["one"]) / n,
        "copied_parent": copied / n, "copy_a": copy_a / n, "copy_b": copy_b / n,
        "single_acc_a": single_correct_a / n, "single_acc_b": single_correct_b / n,
        "worst_classes": [{"class": CLASSES[c], "rate": v} for c, v in worst],
    }, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n→ {out}")


if __name__ == "__main__":
    main()
