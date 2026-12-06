"""两种迁移方向对比：混合预训练→单样本微调  vs  单样本预训练→混合微调。

配置（读出层是线性多标签探针，5 折，同一测试集）：
  S only        只用单标签训练
  M only        只用合成混合训练（K∈1..3，多热标签）
  S→M           单标签预训练，再在混合上微调
  M→S           混合预训练，再在单标签上微调
  joint         单标签 + 混合一起训练

测试：
  单源：留出折 ESC（准确率，argmax）
  混合：1/2/3/4 源各 60 条混在一起（rel0.6 的全对率、至少一个、F1；另报双源全对）

用法：python dev/exp_pretrain_order.py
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


def new_probe(d):
    return nn.Linear(d, len(CLASSES))


def fit(model, F, Y, epochs, lr):
    mu, sd = F.mean(0), F.std(0) + 1e-6
    A = torch.tensor((F - mu) / sd, dtype=torch.float32)
    yt = torch.tensor(Y, dtype=torch.float32)
    opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=1e-3)
    lossf = nn.BCEWithLogitsLoss()
    for _ in range(epochs):
        perm = torch.randperm(len(A))
        for i in range(0, len(perm), 128):
            ii = perm[i:i + 128]
            loss = lossf(model(A[ii]), yt[ii])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
    return mu, sd


def score(model, mu, sd, F):
    model.eval()
    with torch.no_grad():
        return torch.sigmoid(model(torch.tensor((F - mu) / sd, dtype=torch.float32))).numpy()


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
    net = make_class(Net)(n_frames=40, tau_m=20.0, seed=args.seed)

    def feats(w):
        return np.concatenate([net.run(w), temporal(w, n_frames=40)])

    t0 = time.time()
    F_esc = np.array([feats(w) for w in W])
    print(f"单标签特征完成 ({time.time()-t0:.0f}s)")

    idx = np.random.default_rng(42).permutation(len(W))
    parts = np.array_split(idx, 5)
    rng = np.random.default_rng(0)
    Y1 = np.eye(len(CLASSES), dtype=np.float32)[y]

    configs = ("S_only", "M_only", "S2M", "M2S", "joint")
    res = {c: defaultdict(list) for c in configs}

    for f in range(5):
        tr, te = np.concatenate([parts[j] for j in range(5) if j != f]), parts[f]
        tr_pool = defaultdict(list)
        for i in tr:
            tr_pool[y[i]].append(W[i])
        te_pool = defaultdict(list)
        for i in te:
            te_pool[y[i]].append(W[i])

        trM, trY = [], []
        for _ in tr:
            K = int(rng.integers(1, 4))
            cs = rng.choice(len(CLASSES), K, replace=False)
            trM.append(mix([tr_pool[c][rng.integers(len(tr_pool[c]))] for c in cs]) if K > 1
                       else tr_pool[cs[0]][rng.integers(len(tr_pool[cs[0]]))])
            lab = np.zeros(len(CLASSES), dtype=np.float32)
            lab[cs] = 1.0
            trY.append(lab)
        F_syn, Y_syn = np.array([feats(w) for w in trM]), np.array(trY)

        Mw, Tm, Ks = [], [], []
        for K in (1, 2, 3, 4):
            for _ in range(60):
                cs = rng.choice(len(CLASSES), K, replace=False)
                ws = [te_pool[c][rng.integers(len(te_pool[c]))] for c in cs]
                Mw.append(ws[0] if K == 1 else mix(ws))
                lab = np.zeros(len(CLASSES), dtype=bool)
                lab[cs] = True
                Tm.append(lab)
                Ks.append(K)
        F_te_mix = np.array([feats(w) for w in Mw])
        Tm, Ks = np.array(Tm), np.array(Ks)

        def evaluate(model, mu, sd):
            S_single = score(model, mu, sd, F_esc[te])
            single_acc = float(np.mean(S_single.argmax(1) == y[te]))
            S = score(model, mu, sd, F_te_mix)
            P = S >= 0.6 * S.max(1, keepdims=True)
            exact = float(np.mean([np.array_equal(p, t) for p, t in zip(P, Tm)]))
            at1 = float(np.mean([(p & t).any() for p, t in zip(P, Tm)]))
            tp = (P & Tm).sum()
            fp = (P & ~Tm).sum()
            fn = (~P & Tm).sum()
            f1 = float(2 * tp / max(2 * tp + fp + fn, 1))
            k2 = float(np.mean([np.array_equal(p, t) for p, t in zip(P[Ks == 2], Tm[Ks == 2])]))
            return single_acc, exact, at1, f1, k2

        for cfg in configs:
            torch.manual_seed(1000)
            model = new_probe(F_esc.shape[1])
            if cfg == "S_only":
                mu, sd = fit(model, F_esc[tr], Y1[tr], 300, 1e-2)
            elif cfg == "M_only":
                mu, sd = fit(model, F_syn, Y_syn, 300, 1e-2)
            elif cfg == "S2M":
                fit(model, F_esc[tr], Y1[tr], 300, 1e-2)
                mu, sd = fit(model, F_syn, Y_syn, 100, 1e-3)
            elif cfg == "M2S":
                fit(model, F_syn, Y_syn, 300, 1e-2)
                mu, sd = fit(model, F_esc[tr], Y1[tr], 100, 1e-3)
            else:  # joint
                F = np.vstack([F_esc[tr], F_syn])
                Y = np.vstack([Y1[tr], Y_syn])
                mu, sd = fit(model, F, Y, 300, 1e-2)
            res[cfg]["metrics"].append(evaluate(model, mu, sd))
        print(f"  fold {f} ({time.time()-t0:.0f}s)")

    out = {}
    print(f"\n{'配置':8s} {'单源准确':>8s} {'混合全对':>8s} {'至少一个':>8s} {'混合F1':>7s} {'双源全对':>8s}")
    for cfg in configs:
        a = np.array(res[cfg]["metrics"])
        mean = a.mean(0)
        out[cfg] = {"single_acc": round(float(mean[0]), 4), "mix_exact": round(float(mean[1]), 4),
                    "mix_at_least_one": round(float(mean[2]), 4), "mix_f1": round(float(mean[3]), 4),
                    "mix_k2_exact": round(float(mean[4]), 4)}
        print(f"{cfg:8s} {mean[0]:8.3f} {mean[1]:8.3f} {mean[2]:8.3f} {mean[3]:7.3f} "
              f"{mean[4]:8.3f}")

    (ROOT / "runs" / "pretrain_order.json").write_text(
        json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print("\n→ runs/pretrain_order.json")


if __name__ == "__main__":
    main()
