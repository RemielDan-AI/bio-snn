"""决定性实验：第二个声源的信息，到底还在不在特征里？

一个假设：网络只「对照」了一次，找到第一个答案；第二个答案根本没经过网络，
是输出层做相似度匹配补出来的。

判据：
  - 如果特征里**还留着**第二个声源的信息 → 用线性探针（只看 1248 维特征）就能同时判出两个类 → 问题在读出层
  - 如果特征里**已经没有**了 → 无论探针多强都判不出来 → 问题在网络（信息在累加时被抹掉）

做法：在合成的两样本混合上分别训练线性探针（multi-label BCE），测留出混合的逐类 AUC：
  探针 A：用「单标签特征」训练
  探针 B：用「混合特征」训练（多热标签）

用法：python dev/exp_mixture_info.py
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


def auc(scores, labels):
    """单类 AUC（正类 vs 负类）。"""
    pos, neg = scores[labels == 1], scores[labels == 0]
    if len(pos) == 0 or len(neg) == 0:
        return float("nan")
    order = np.argsort(np.concatenate([pos, neg]))
    ranks = np.empty(len(order))
    ranks[order] = np.arange(1, len(order) + 1)
    rp = ranks[: len(pos)].sum()
    return float((rp - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg)))


def train_probe(F, Y, epochs=300):
    torch.manual_seed(1000)
    mu, sd = F.mean(0), F.std(0) + 1e-6
    A = torch.tensor((F - mu) / sd, dtype=torch.float32)
    yt = torch.tensor(Y, dtype=torch.float32)
    model = nn.Linear(A.shape[1], Y.shape[1])
    opt = torch.optim.Adam(model.parameters(), lr=1e-2, weight_decay=1e-3)
    lossf = nn.BCEWithLogitsLoss()
    for _ in range(epochs):
        perm = torch.randperm(len(A))
        for i in range(0, len(perm), 128):
            ii = perm[i:i + 128]
            loss = lossf(model(A[ii]), yt[ii])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
    model.eval()
    return model, mu, sd


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--aug", type=int, default=2, help="每条训练样本合成几个混合")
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
    Y1 = np.eye(len(CLASSES), dtype=np.float32)[y]

    res = {name: defaultdict(list) for name in ("probe_single", "probe_mix")}
    for f in range(5):
        tr = np.concatenate([parts[j] for j in range(5) if j != f])
        te = parts[f]
        pool = defaultdict(list)
        for i in te:
            pool[y[i]].append(W[i])
        # 测试混合（留出折）
        Mw, Tm = [], []
        for _ in range(100):
            cs = rng.choice(len(CLASSES), 2, replace=False)
            Mw.append(mix([pool[c][rng.integers(len(pool[c]))] for c in cs]))
            lab = np.zeros(len(CLASSES), dtype=np.float32)
            lab[cs] = 1.0
            Tm.append(lab)
        Fte = np.array([feats(w) for w in Mw])
        Tm = np.array(Tm)

        # 探针 A：单标签训练
        mA, muA, sdA = train_probe(F[tr], Y1[tr])
        with torch.no_grad():
            sA = torch.sigmoid(mA(torch.tensor((Fte - muA) / sdA, dtype=torch.float32))).numpy()
        # 探针 B：混合特征训练（训练折合成混合）
        tr_pool = defaultdict(list)
        for i in tr:
            tr_pool[y[i]].append(W[i])
        trM, trY = [], []
        for i in tr:
            for _ in range(args.aug):
                cs = rng.choice(len(CLASSES), 2, replace=False)
                trM.append(mix([tr_pool[c][rng.integers(len(tr_pool[c]))] for c in cs]))
                lab = np.zeros(len(CLASSES), dtype=np.float32)
                lab[cs] = 1.0
                trY.append(lab)
        Ftr_m = np.array([feats(w) for w in trM])
        mB, muB, sdB = train_probe(Ftr_m, np.array(trY))
        with torch.no_grad():
            sB = torch.sigmoid(mB(torch.tensor((Fte - muB) / sdB, dtype=torch.float32))).numpy()

        for c in range(len(CLASSES)):
            res["probe_single"][c].append(auc(sA[:, c], Tm[:, c]))
            res["probe_mix"][c].append(auc(sB[:, c], Tm[:, c]))
        print(f"  fold {f} done ({time.time()-t0:.0f}s)")

    out = {}
    for name, per in res.items():
        aucs = {CLASSES[c]: float(np.nanmean(v)) for c, v in per.items()}
        out[name] = {"mean_auc": float(np.nanmean(list(aucs.values()))), "per_class": aucs}
        print(f"{name:13s} 平均 AUC {out[name]['mean_auc']:.3f}  " +
              " ".join(f"{CLASSES[c][:5]}={np.nanmean(per[c]):.2f}" for c in range(len(CLASSES))))

    (ROOT / "runs" / "mixture_info.json").write_text(
        json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print("\n→ runs/mixture_info.json")


if __name__ == "__main__":
    main()
