"""把抑制性权重改成负数（w=+1/−1 直接存储），以及 E/I 比例扫描。

两种权重表示：
  unsigned（现行）：w 全为正（1.0），使用时乘 sg=±1
  signed         ：w 直接存 +1（兴奋）/ −1（抑制），使用时不再乘 sg
                    → STDP 的 Δw 直接作用在带符号的权重上：
                      兴奋突触 Δw>0 = 更强；抑制突触 Δw>0 = 抑制变弱（反向效果）

E/I 比例扫描（unsigned 版）：p_inh ∈ {0.1, 0.2, 0.3, 0.4}

其余保持当前最优：N=330、L=0.65、drive2/syn1、A±0.4/0.2、读出 MLP-512（余弦 LR 200ep）。

用法：python dev/exp_signed_ei.py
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
from scipy.spatial import cKDTree
from scipy.signal import butter, filtfilt

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "dev"))
from run_eval import load_temporal  # noqa: E402
from exp_fast_stdp import load_wav, NF  # noqa: E402

ESC = ROOT.parent / "audio-cnn" / "data" / "ESC-50-master"
N, L = 330, (330 / 1200.0) ** (1 / 3)
SR = 8000
FIELD = 0.5
DG, SG, AP, AM, TAU = 2.0, 1.0, 0.4, 0.2, 2.4


class NetSigned:
    def __init__(self, n=N, n_ch=12, L=L, seed=1, p_inh=0.2):
        r = np.random.default_rng(seed)
        self.n, self.nch, self.nf, self.tau_m = n, n_ch, NF, 20.0
        self.pos = r.random((n, 3)) * L
        self.ch = r.integers(0, n_ch, n)
        self.ch_freq = np.geomspace(100, 3500, n_ch)
        tree = cKDTree(self.pos)
        nb = tree.query_ball_point(self.pos, 0.10)
        pl, ql = [], []
        for i, cs in enumerate(nb):
            for j in cs:
                if j != i:
                    pl.append(i)
                    ql.append(j)
        self.pre = np.array(pl, int)
        self.post = np.array(ql, int)
        self.w_base = np.ones(len(self.pre), dtype=np.float32)
        self.is_e = np.ones(n, bool)
        self.is_e[r.random(n) < p_inh] = False
        self.sg = np.where(self.is_e[self.pre], 1.0, -1.0).astype(np.float32)
        nb2 = tree.query_ball_point(self.pos, 0.20)
        fl, ft, fd = [], [], []
        for i, cs in enumerate(nb2):
            for j in cs:
                if j == i:
                    continue
                fl.append(i)
                ft.append(j)
                fd.append(np.linalg.norm(self.pos[i] - self.pos[j]))
        self.f_from = np.array(fl, int)
        self.f_to = np.array(ft, int)
        self.f_decay = np.exp(-np.array(fd) / 0.10)
        self.indeg = len(self.pre) / n
        self.p_inh = float((~self.is_e).mean())

    def band_energy(self, wav):
        T = self.nf
        seglen = len(wav) // T
        env = np.zeros((T, self.nch))
        for c in range(self.nch):
            f0 = self.ch_freq[c]
            lo = max(20, f0 * 0.7) / (SR / 2)
            hi = min(SR / 2 - 1, f0 * 1.4) / (SR / 2)
            if lo >= hi:
                continue
            b, a = butter(2, [lo, hi], btype="band")
            f = filtfilt(b, a, wav)
            for t in range(T):
                seg = f[t * seglen:(t + 1) * seglen]
                env[t, c] = np.abs(seg).mean() if len(seg) else 0
        return np.log1p(env * 100)

    def run(self, wav, signed=False):
        env = self.band_energy(wav)
        # 初始权重：signed 时直接是 ±1
        w = (self.sg.copy() if signed else self.w_base.copy())
        V = np.zeros(self.n)
        pd = np.zeros(self.n)
        prev = np.zeros(self.n, dtype=bool)
        tp = np.zeros(self.n, np.float32)
        tq = np.zeros(self.n, np.float32)
        d = float(np.exp(-1.0 / TAU))
        c = np.zeros(self.n, int)
        for t in range(self.nf):
            drive = env[t][self.ch]
            for _ in range(30):
                V0 = V.copy()
                act = prev[self.pre].astype(np.float32)
                if signed:
                    syn = np.bincount(self.post, weights=w * act, minlength=self.n)
                else:
                    syn = np.bincount(self.post, weights=w * act * self.sg, minlength=self.n)
                fld = FIELD * np.bincount(self.f_to, weights=pd[self.f_from] * self.f_decay,
                                          minlength=self.n) if len(self.f_to) else np.zeros(self.n)
                V += (1.0 / self.tau_m) * (drive * DG + syn * SG + fld - V) - 0.01
                spk = V > 2.0
                V[spk] = 0.0
                pd[:] = np.abs(V - V0)
                c += spk.astype(int)
                sf = spk.astype(np.float32)
                w += AP * sf[self.post] * tp[self.pre]
                w -= AM * sf[self.pre] * tq[self.post]
                if signed:
                    exc = self.sg > 0
                    w = np.where(exc, np.clip(w, 0.05, 3.0), np.clip(w, -3.0, -0.05))
                else:
                    np.clip(w, 0.05, 3.0, out=w)
                tp = d * tp + sf
                tq = d * tq + sf
                prev = spk
        return c


def mlp_cv(X, y, folds, nC, hidden=512, epochs=200, dropout=0.3):
    accs = []
    for f, (tr, te) in enumerate(folds):
        torch.manual_seed(1000 + f)
        mu, sd = X[tr].mean(0), X[tr].std(0) + 1e-6
        A = torch.tensor((X[tr] - mu) / sd, dtype=torch.float32)
        yt = torch.tensor(y[tr])
        B = torch.tensor((X[te] - mu) / sd, dtype=torch.float32)
        m = nn.Sequential(nn.Linear(A.shape[1], hidden), nn.ReLU(), nn.Dropout(dropout),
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
    import csv
    rows = list(csv.DictReader(open(ESC / "meta" / "esc50.csv", encoding="utf-8")))
    classes = sorted({r["category"] for r in rows})
    ci = {c: i for i, c in enumerate(classes)}
    nC = len(classes)
    by = defaultdict(list)
    for r in rows:
        by[r["category"]].append(ESC / "audio" / r["filename"])
    W, y = [], []
    for c in classes:
        for p in by[c]:
            W.append(load_wav(p))
            y.append(ci[c])
    y = np.array(y)
    idx = np.random.default_rng(42).permutation(len(y))
    parts = np.array_split(idx, 5)
    folds = [(np.concatenate([parts[j] for j in range(5) if j != f]), parts[f]) for f in range(5)]
    temporal = load_temporal(ESC)["temporal_feats"]
    T = np.array([temporal(w, n_frames=NF) for w in W], dtype=np.float32)

    cfgs = [
        ("unsigned p=0.2（现行）", dict(p_inh=0.2), False),
        ("signed p=0.2", dict(p_inh=0.2), True),
        ("unsigned p=0.1", dict(p_inh=0.1), False),
        ("unsigned p=0.3", dict(p_inh=0.3), False),
        ("unsigned p=0.4", dict(p_inh=0.4), False),
    ]
    out = {}
    print(f"{'配置':26s} {'实际E/I':>8s} {'发放率':>7s} {'准确率':>14s}")
    for name, kw, signed in cfgs:
        t0 = time.time()
        net = NetSigned(**kw)
        F = np.array([net.run(w_, signed=signed) for w_ in W], dtype=np.float32)
        X = np.hstack([F, T])
        a, s = mlp_cv(X, y, folds, nC)
        fired = float((F > 0).mean())
        out[name] = {"p_inh": round(net.p_inh, 3), "fired": round(fired, 4),
                     "acc": round(a, 4), "std": round(s, 4), "secs": round(time.time() - t0, 0)}
        print(f"{name:26s} {net.p_inh:8.2f} {fired*100:6.1f}% {a:.3f} ± {s:.3f}")

    (ROOT / "runs" / "signed_ei.json").write_text(
        json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print("\n→ runs/signed_ei.json")


if __name__ == "__main__":
    main()
