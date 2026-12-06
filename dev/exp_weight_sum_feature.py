"""在计数之外，再加「同样时间内权重×激活的累加」作为特征。

你提的：不只是「发了多少次」，还要「这段时间里它收到/发出的加权电流总量」。
实现：对每个神经元 i，累加每个时间步的突触电流
    syn_i(t) = Σ_j w_eff(ji) · act_j(t)
于是每个神经元多出一个「加权输入总量」，与发放计数并列。

对比（同一批 ESC 2000 条、同折、同读出）：
  counts        仅发放计数（现行，330 维）
  sums         仅加权电流累加（330 维）
  counts+sums   两者拼接（660 维）
  counts+logsum 计数 + log1p(加权累加)
时间特征（48 维）在全部配置里都保留。

用法：python dev/exp_weight_sum_feature.py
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

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "dev"))
from run_eval import load_temporal  # noqa: E402
from exp_fast_stdp import FastSTDPNet, load_wav, NF, FIELD  # noqa: E402

ESC = ROOT.parent / "audio-cnn" / "data" / "ESC-50-master"
N, L = 330, (330 / 1200.0) ** (1 / 3)
DG, SG, AP, AM, TAU = 2.0, 1.0, 0.4, 0.2, 2.4


def run_counts_and_sums(net, wav):
    """返回 (发放计数, 加权电流累加)，各 (N,)。"""
    env = net.band_energy(wav)
    dw = np.zeros_like(net.w_base)
    V = np.zeros(net.n)
    pd = np.zeros(net.n)
    prev = np.zeros(net.n, dtype=bool)
    tp = np.zeros(net.n, np.float32)
    tq = np.zeros(net.n, np.float32)
    d = float(np.exp(-1.0 / TAU))
    c = np.zeros(net.n, int)
    s = np.zeros(net.n, np.float64)
    for t in range(net.nf):
        drive = env[t][net.ch]
        for _ in range(30):
            V0 = V.copy()
            act = prev[net.pre].astype(np.float32)
            w_eff = np.clip(net.w_base + dw, 0.05, 3.0)
            syn = np.bincount(net.post, weights=w_eff * act * net.sg, minlength=net.n)
            s += syn                                   # ← 加权电流累加
            fld = FIELD * np.bincount(net.f_to, weights=pd[net.f_from] * net.f_decay,
                                      minlength=net.n) if len(net.f_to) else np.zeros(net.n)
            V += (1.0 / net.tau_m) * (drive * DG + syn * SG + fld - V) - 0.01
            spk = V > 2.0
            V[spk] = 0.0
            pd[:] = np.abs(V - V0)
            c += spk.astype(int)
            sf = spk.astype(np.float32)
            dw += AP * sf[net.post] * tp[net.pre]
            dw -= AM * sf[net.pre] * tq[net.post]
            np.clip(dw, -1.5, 1.5, out=dw)
            tp = d * tp + sf
            tq = d * tq + sf
            prev = spk
    return c, s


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

    cache = ROOT / "runs" / "feat_counts_sums.npz"
    if cache.exists():
        d = np.load(cache)
        C, S = d["C"], d["S"]
        print(f"复用缓存 counts {C.shape} sums {S.shape}")
    else:
        t0 = time.time()
        net = FastSTDPNet(n=N, L=L, a_plus=AP)
        C, S = [], []
        for w_ in W:
            c, s = run_counts_and_sums(net, w_)
            C.append(c)
            S.append(s)
        C, S = np.array(C, dtype=np.float32), np.array(S, dtype=np.float32)
        np.savez_compressed(cache, C=C, S=S)
        print(f"counts {C.shape} / sums {S.shape} ({time.time()-t0:.0f}s)")

    print(f"sums 统计：min {S.min():.2f}  中位 {np.median(S):.1f}  最大 {S.max():.1f}  "
          f"零值 {100*(S==0).mean():.1f}%  偏度 {float(np.mean(((S-S.mean(0))**3).mean(0)/(S.std(0)**3+1e-9))):.2f}")

    cfgs = {
        "counts": np.hstack([C, T]),
        "sums": np.hstack([S, T]),
        "counts+sums": np.hstack([C, S, T]),
        "counts+logsum": np.hstack([C, np.log1p(np.abs(S)), T]),
    }
    out = {}
    print(f"\n{'特征':16s} {'维度':>5s} {'准确率':>14s}")
    for name, X in cfgs.items():
        a, s = mlp_cv(X, y, folds, nC)
        out[name] = {"dim": int(X.shape[1]), "acc": round(a, 4), "std": round(s, 4)}
        print(f"{name:16s} {X.shape[1]:5d} {a:.3f} ± {s:.3f}")

    (ROOT / "runs" / "weight_sum_feature.json").write_text(
        json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print("\n→ runs/weight_sum_feature.json")


if __name__ == "__main__":
    main()
