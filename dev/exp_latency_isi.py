"""补充「计数丢掉的时序信息」：首次发放时刻（latency）与发放间隔（ISI）统计。

现在的特征只记「发了多少次」，把 1200 个时间步压成一个数。
这里给每个神经元再加两个时序量：
  latency  首次发放发生在第几步（归一化到 0~1；未发放记 1.5）
  isi_cv   发放间隔的变异系数（std/mean；少于 2 次发放记 0）
对比：counts / counts+latency / counts+isi / counts+latency+isi（时间特征 48 维始终保留）

用法：python dev/exp_latency_isi.py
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
from run_eval import load_temporal  # noqa: E402
from exp_fast_stdp import load_wav, NF  # noqa: E402
from exp_signed_ei import NetSigned, mlp_cv  # noqa: E402

ESC = ROOT.parent / "audio-cnn" / "data" / "ESC-50-master"
N, L = 330, (330 / 1200.0) ** (1 / 3)
DG, SG, AP, AM, TAU, FIELD = 2.0, 1.0, 0.4, 0.2, 2.4, 0.5


def run_temporal(net, wav):
    """返回 (counts, latency, isi_cv)。"""
    env = net.band_energy(wav)
    w = net.w_base.copy()
    V = np.zeros(net.n)
    pd = np.zeros(net.n)
    prev = np.zeros(net.n, dtype=bool)
    tp = np.zeros(net.n, np.float32)
    tq = np.zeros(net.n, np.float32)
    d = float(np.exp(-1.0 / TAU))
    c = np.zeros(net.n, int)
    first = np.full(net.n, -1, dtype=np.int32)
    last = np.full(net.n, -1, dtype=np.int32)
    isi_sum = np.zeros(net.n)
    isi_sq = np.zeros(net.n)
    step = 0
    for t in range(net.nf):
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
            c += spk.astype(int)
            idx = np.where(spk)[0]
            if len(idx):
                delta = step - last[idx]
                has_prev = last[idx] >= 0
                isi_sum[idx[has_prev]] += delta[has_prev]
                isi_sq[idx[has_prev]] += delta[has_prev] ** 2
                last[idx] = step
                newly = first[idx] < 0
                first[idx[newly]] = step
            sf = spk.astype(np.float32)
            w += AP * sf[net.post] * tp[net.pre]
            w -= AM * sf[net.pre] * tq[net.post]
            np.clip(w, 0.05, 3.0, out=w)
            tp = d * tp + sf
            tq = d * tq + sf
            prev = spk
            step += 1
    total = net.nf * 30
    lat = np.where(first >= 0, first / total, 1.5).astype(np.float32)
    n_isi = np.maximum(c - 1, 0)
    mean_isi = np.where(n_isi > 0, isi_sum / np.maximum(n_isi, 1), 0)
    var_isi = np.where(n_isi > 1, isi_sq / np.maximum(n_isi, 1) - mean_isi ** 2, 0)
    isi_cv = np.where(mean_isi > 0, np.sqrt(np.maximum(var_isi, 0)) / np.maximum(mean_isi, 1e-6), 0)
    return c, lat, isi_cv.astype(np.float32)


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

    cache = ROOT / "runs" / "feat_temporal_extra.npz"
    if cache.exists():
        d = np.load(cache)
        C, LAT, ISI = d["C"], d["LAT"], d["ISI"]
        print("复用缓存")
    else:
        t0 = time.time()
        net = NetSigned(n=N, n_ch=12, L=L, p_inh=0.2)
        C, LAT, ISI = [], [], []
        for w_ in W:
            c, la, isi = run_temporal(net, w_)
            C.append(c)
            LAT.append(la)
            ISI.append(isi)
        C = np.array(C, dtype=np.float32)
        LAT = np.array(LAT, dtype=np.float32)
        ISI = np.array(ISI, dtype=np.float32)
        np.savez_compressed(cache, C=C, LAT=LAT, ISI=ISI)
        print(f"提取完成 ({time.time()-t0:.0f}s)")

    cfgs = {
        "counts": np.hstack([C, T]),
        "counts+latency": np.hstack([C, LAT, T]),
        "counts+isi": np.hstack([C, ISI, T]),
        "counts+latency+isi": np.hstack([C, LAT, ISI, T]),
    }
    out = {}
    print(f"\n{'特征':22s} {'维度':>5s} {'准确率':>14s}")
    for name, X in cfgs.items():
        a, s = mlp_cv(X, y, folds, nC)
        out[name] = {"dim": int(X.shape[1]), "acc": round(a, 4), "std": round(s, 4)}
        print(f"{name:22s} {X.shape[1]:5d} {a:.3f} ± {s:.3f}")

    (ROOT / "runs" / "latency_isi.json").write_text(
        json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print("\n→ runs/latency_isi.json")


if __name__ == "__main__":
    main()
