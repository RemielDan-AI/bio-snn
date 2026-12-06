"""实际部署时不知道有几个声源：哪种「决定报几个」的规则最好用？

测试集 = 1/2/3/4 个声源各 100 条（共 400），**混合在一起**，模型不知道真实个数。
对比五类规则：
  argmax            只报 1 个
  top2 / top3       固定个数
  thr t             概率 > t 的都报（按 top1 兜底）
  rel alpha         概率 > alpha * 最大概率的都报
  gap delta         top1 必报；后续只要与 top1 的差 < delta 就继续报

指标：完全正确率（集合相等）、至少一个、精确/召回/F1、平均报几个（真实平均 2.5）。

用法：python dev/exp_mixture_policy.py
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

    idx = np.random.default_rng(42).permutation(len(W))
    parts = np.array_split(idx, 5)
    rng = np.random.default_rng(0)
    t0 = time.time()

    S_all, T_all = [], []
    for f in range(5):
        tr = np.concatenate([parts[j] for j in range(5) if j != f])
        tr_pool = defaultdict(list)
        for i in tr:
            tr_pool[y[i]].append(W[i])
        trM, trY = [], []
        for _ in tr:
            K = int(rng.integers(1, 4))
            cs = rng.choice(len(CLASSES), K, replace=False)
            trM.append(mix([tr_pool[c][rng.integers(len(tr_pool[c]))] for c in cs]) if K > 1
                       else tr_pool[cs[0]][rng.integers(len(tr_pool[cs[0]]))])
            lab = np.zeros(len(CLASSES), dtype=np.float32)
            lab[cs] = 1.0
            trY.append(lab)
        model, mu, sd = train_probe(np.array([feats(w) for w in trM]), np.array(trY))

        te_pool = defaultdict(list)
        for i in parts[f]:
            te_pool[y[i]].append(W[i])
        Mw, Tm = [], []
        for K in (1, 2, 3, 4):
            for _ in range(100):
                cs = rng.choice(len(CLASSES), K, replace=False)
                ws = [te_pool[c][rng.integers(len(te_pool[c]))] for c in cs]
                Mw.append(ws[0] if K == 1 else mix(ws))
                lab = np.zeros(len(CLASSES), dtype=bool)
                lab[cs] = True
                Tm.append(lab)
        Fte = np.array([feats(w) for w in Mw])
        with torch.no_grad():
            S_all.append(torch.sigmoid(model(torch.tensor((Fte - mu) / sd,
                                                           dtype=torch.float32))).numpy())
        T_all.append(np.array(Tm))
        print(f"  fold {f} ({time.time()-t0:.0f}s)")

    S, T = np.vstack(S_all), np.vstack(T_all)
    n = len(S)
    true_cnt = T.sum(1).mean()

    rules = {}

    def evaluate(name, P):
        exact = np.mean([np.array_equal(p, t) for p, t in zip(P, T)])
        at1 = np.mean([(p & t).any() for p, t in zip(P, T)])
        tp = (P & T).sum()
        fp = (P & ~T).sum()
        fn = (~P & T).sum()
        f1 = 2 * tp / max(2 * tp + fp + fn, 1)
        prec = tp / max(tp + fp, 1)
        rec = tp / max(tp + fn, 1)
        rules[name] = {"exact": round(float(exact), 4), "at_least_one": round(float(at1), 4),
                       "f1": round(float(f1), 4), "precision": round(float(prec), 4),
                       "recall": round(float(rec), 4), "avg_pred": round(float(P.sum(1).mean()), 2)}
        print(f"{name:18s} 全对 {exact:.3f}  至少一个 {at1:.3f}  F1 {f1:.3f}  "
              f"精确 {prec:.3f}  召回 {rec:.3f}  平均报 {P.sum(1).mean():.2f}")

    def topk(k):
        P = np.zeros_like(T)
        for i in range(n):
            P[i, np.argsort(-S[i])[:k]] = True
        return P

    evaluate("argmax", topk(1))
    evaluate("top2", topk(2))
    evaluate("top3", topk(3))

    for t in (0.2, 0.3, 0.4, 0.5):
        P = S > t
        empty = P.sum(1) == 0
        P[empty, S[empty].argmax(1)] = True
        evaluate(f"thr{t:.1f}", P)

    for alpha in (0.5, 0.6, 0.7, 0.8):
        P = S >= alpha * S.max(1, keepdims=True)
        evaluate(f"rel{alpha:.1f}", P)

    for delta in (0.1, 0.2, 0.3):
        P = np.zeros_like(T)
        for i in range(n):
            order = np.argsort(-S[i])
            P[i, order[0]] = True
            for j in order[1:]:
                if S[i, order[0]] - S[i, j] < delta:
                    P[i, j] = True
                else:
                    break
        evaluate(f"gap{delta:.1f}", P)

    out = {"n": int(n), "true_avg_count": round(float(true_cnt), 2), "rules": rules}
    (ROOT / "runs" / "mixture_policy.json").write_text(
        json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n真实平均声源数 {true_cnt:.2f} → runs/mixture_policy.json")


if __name__ == "__main__":
    main()
