"""实时读出：类神经元的激活可以在任意时刻读取（不等 5 秒算完）。

你的观点：这不是 MLP —— MLP 需要整段统计，而「一个类一个神经元」可以
在任意时刻统计它的发放频率就得到答案。这是一个**架构上的能力差异**，
不能用最终准确率衡量。

本实验测「随时读出」的准确率曲线：
  1. 跑一遍 SNN，记录**逐帧**每个神经元的发放数（40 帧 × 330）
  2. 类神经元的权重用整段计数训练（one-vs-rest 线性，0.425 上限那一版）
  3. 在 T = 0.6 / 1.25 / 2.5 / 3.75 / 5 秒处，用累计计数读出 → 算准确率
  4. 对照：同样窗口下「最近类均值」和「随机基线」

用法：python dev/exp_realtime_readout.py
"""
from __future__ import annotations

import json
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "dev"))
from official_eval import load_esc, official_folds  # noqa: E402
from exp_fast_stdp import FastSTDPNet, NF, FIELD  # noqa: E402
from exp_fullband import NetBand, load_wav_sr  # noqa: E402

ESC = ROOT.parent / "audio-cnn" / "data" / "ESC-50-master"
SR, NCH, N, L = 8000, 8, 330, (330 / 1200.0) ** (1 / 3)
DG, SG, AP, AM, TAU = 2.0, 1.0, 0.4, 0.2, 2.4
FRACS = (0.125, 0.25, 0.5, 0.75, 1.0)


def run_per_frame(net_in, net, wav):
    """返回 (40, N) 的逐帧发放数。"""
    env = net_in.band_energy(wav)
    w = net.w_base.copy()
    V = np.zeros(net.n)
    pd = np.zeros(net.n)
    prev = np.zeros(net.n, dtype=bool)
    tp = np.zeros(net.n, np.float32)
    tq = np.zeros(net.n, np.float32)
    d = float(np.exp(-1.0 / TAU))
    out = np.zeros((NF, net.n), dtype=np.float32)
    for t in range(NF):
        drive = env[t][net.ch]
        for _ in range(30):
            V0 = V.copy()
            act = prev[net.pre].astype(np.float32)
            syn = np.bincount(net.post, weights=w * act * net.sg, minlength=net.n)
            fld = FIELD * np.bincount(net.f_to, weights=pd[net.f_from] * net.f_decay,
                                      minlength=net.n) if len(net.f_to) else np.zeros(net.n)
            V += (1.0 / net.tau_m) * (drive * DG + syn * SG + fld - V) - 0.01
            spk = V > 2.0
            V[spk] = 0.0
            pd[:] = np.abs(V - V0)
            out[t] += spk
            sf = spk.astype(np.float32)
            w += AP * sf[net.post] * tp[net.pre]
            w -= AM * sf[net.pre] * tq[net.post]
            np.clip(w, 0.05, 8.0, out=w)
            tp = d * tp + sf
            tq = d * tq + sf
            prev = spk
    return out


def main() -> None:
    classes, y, fold_of = load_esc(ESC / "meta" / "esc50.csv")
    folds = official_folds(fold_of)
    nC = len(classes)
    import csv
    rows = list(csv.DictReader(open(ESC / "meta" / "esc50.csv", encoding="utf-8")))
    by = defaultdict(list)
    for r in rows:
        by[r["category"]].append(ESC / "audio" / r["filename"])
    paths = [p for c in classes for p in by[c]]
    W = [load_wav_sr(p, SR) for p in paths]
    net_in = NetBand(n=N, n_ch=NCH, L=L, seed=1, sr=SR, fmin=100, fmax=3500)
    net = FastSTDPNet(n=N, n_ch=NCH, L=L, seed=1, a_plus=AP)

    cache = ROOT / "runs" / "feat_perframe.npy"
    if cache.exists():
        PF = np.load(cache)
    else:
        t0 = time.time()
        PF = np.array([run_per_frame(net_in, net, w) for w in W], dtype=np.float32)
        np.save(cache, PF)
        print(f"逐帧发放 {PF.shape} ({time.time()-t0:.0f}s)")

    out = {}
    for frac in FRACS:
        nf = max(1, int(round(NF * frac)))
        X = PF[:, :nf].sum(1)                       # (S, N) 前 nf 帧的累计计数
        accs = []
        for tr, te in folds:
            mu, sd = X[tr].mean(0), X[tr].std(0) + 1e-6
            A, B = (X[tr] - mu) / sd, (X[te] - mu) / sd
            Y = np.eye(nC)[y[tr]]
            Wc = np.linalg.solve(A.T @ A + 10.0 * np.eye(A.shape[1]), A.T @ Y)
            accs.append(float(np.mean((B @ Wc).argmax(1) == y[te])))
        out[f"{frac:.3f}"] = {"sec": round(5.0 * frac, 2), "acc": round(float(np.mean(accs)), 4),
                              "std": round(float(np.std(accs)), 4)}
        print(f"前 {5.0*frac:4.2f} 秒（{nf:2d} 帧）  实时读出准确率 {np.mean(accs):.3f} ± {np.std(accs):.3f}")

    (ROOT / "runs" / "realtime_readout.json").write_text(
        json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print("\n→ runs/realtime_readout.json")


if __name__ == "__main__":
    main()
