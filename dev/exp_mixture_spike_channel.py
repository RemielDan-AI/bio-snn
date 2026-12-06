"""混合任务：在 2 通道能量图之外，加一个「逐帧突发性」通道（每帧 8 带各一个值）。

突发性 = log(该帧该带能量 / 相邻 3 帧均值)，>0 表示这一帧比周围更尖（瞬态）。

对照：2 通道（幅度+RMS） vs 3 通道（+突发性）。
CNN(32/64/128, 平均⊕最大)，多标签 BCE + pos_weight=20，30 epoch。

用法：python dev/exp_mixture_spike_channel.py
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
from scipy.signal import butter, filtfilt

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "dev"))
from official_eval import load_esc, official_folds  # noqa: E402
from exp_fullband import load_wav_sr  # noqa: E402
from exp_dual_channel import CNN2  # noqa: E402
from exp_mixture_hybrid import metrics  # noqa: E402

ESC = ROOT.parent / "audio-cnn" / "data" / "ESC-50-master"
SR, NCH, NF = 8000, 8, 40
FREQS = np.geomspace(100, 3500, NCH)
POS_W = 20.0


def mix_two(a, b):
    n = min(len(a), len(b))
    return a[:n] / (np.sqrt((a[:n] ** 2).mean()) + 1e-9) + \
        b[:n] / (np.sqrt((b[:n] ** 2).mean()) + 1e-9)


def spike_map(wav):
    seg = len(wav) // NF
    rms = np.zeros((NF, NCH), dtype=np.float32)
    for c, f0 in enumerate(FREQS):
        lo = max(20.0, f0 * 0.7) / (SR / 2)
        hi = min(SR / 2 - 1, f0 * 1.4) / (SR / 2)
        if lo >= hi:
            continue
        b, a = butter(2, [lo, hi], btype="band")
        f = filtfilt(b, a, wav)
        for t in range(NF):
            s = f[t * seg:(t + 1) * seg]
            if len(s):
                rms[t, c] = (s ** 2).mean()
    rms = rms + 1e-9
    k = np.ones(3) / 3
    base = np.apply_along_axis(lambda v: np.convolve(v, k, mode="same"), 0, rms)
    return np.log(rms / (base + 1e-9)).astype(np.float32)


def main() -> None:
    classes, y, fold_of = load_esc()
    folds = official_folds(fold_of)
    nC = len(classes)
    import csv
    rows = list(csv.DictReader(open(ESC / "meta" / "esc50.csv", encoding="utf-8")))
    by = defaultdict(list)
    for r in rows:
        by[r["category"]].append(ESC / "audio" / r["filename"])
    paths = [p for c in classes for p in by[c]]
    W = [load_wav_sr(p, SR) for p in paths]

    Ec_a = np.load(ROOT / "runs" / "feat_energy8.npy")
    Ec_r = np.load(ROOT / "runs" / "power_mix.npz")["Ec"]
    am = np.load(ROOT / "runs" / "amp_mix_tri.npz")
    pm = np.load(ROOT / "runs" / "power_mix.npz")
    fm = np.load(ROOT / "runs" / "feat_mix_nch8.npz")
    tri, tei = fm["tri"], fm["tei"]
    Yte = [set([y[i], y[j]]) for i, j in tei]

    cache = ROOT / "runs" / "spike_map.npz"
    if cache.exists():
        d = np.load(cache)
        Sp_c, Sp_tr, Sp_te = d["c"], d["tr"], d["te"]
        print("复用突发性特征")
    else:
        t0 = time.time()
        Sp_c = np.array([spike_map(w) for w in W], dtype=np.float32)
        Sp_tr = np.array([spike_map(mix_two(W[i], W[j])) for i, j in tri], dtype=np.float32)
        Sp_te = np.array([spike_map(mix_two(W[i], W[j])) for i, j in tei], dtype=np.float32)
        np.savez_compressed(cache, c=Sp_c, tr=Sp_tr, te=Sp_te)
        print(f"突发性图计算完成 {time.time()-t0:.0f}s")

    out = {}
    for use_spike in (False, True):
        P = []
        t0 = time.time()
        for f, (tr, te) in enumerate(folds):
            use_tr = np.where(fold_of[tri[:, 0]] == f + 1)[0]
            use_te = np.where(fold_of[tei[:, 0]] == f + 1)[0]
            chans_c = [Ec_a[tr], Ec_r[tr]] + ([Sp_c[tr]] if use_spike else [])
            chans_m = [am["Etr"][use_tr], pm["Etr"][use_tr]] + ([Sp_tr[use_tr]] if use_spike else [])
            E = np.concatenate([np.stack(chans_c, 1), np.stack(chans_m, 1)], 0)   # (S,C,40,8)
            Yt = np.vstack([np.eye(nC, dtype=np.float32)[y[tr]],
                            np.clip(np.eye(nC, dtype=np.float32)[[y[tri[k, 0]] for k in use_tr]]
                                    + np.eye(nC, dtype=np.float32)[[y[tri[k, 1]] for k in use_tr]], 0, 1)])
            X = torch.tensor(E, dtype=torch.float32)
            mu = X.mean((0, 2, 3), keepdim=True)
            sd = X.std((0, 2, 3), keepdim=True) + 1e-6
            A_ = ((X - mu) / sd).permute(0, 1, 3, 2)                              # (S,C,8,40)
            Ytt = torch.tensor(Yt)
            torch.manual_seed(1000 + f)
            m = CNN2(nC, A_.shape[1])
            opt = torch.optim.Adam(m.parameters(), lr=1e-3, weight_decay=1e-4)
            sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=30)
            pw = torch.tensor([POS_W] * nC)
            for ep in range(30):
                perm = torch.randperm(len(A_))
                for i in range(0, len(perm), 64):
                    ii = perm[i:i + 64]
                    loss = nn.functional.binary_cross_entropy_with_logits(m(A_[ii]), Ytt[ii], pos_weight=pw)
                    opt.zero_grad(set_to_none=True)
                    loss.backward()
                    opt.step()
                sch.step()
            m.eval()
            chans_t = [am["Ete"][use_te], pm["Ete"][use_te]] + ([Sp_te[use_te]] if use_spike else [])
            Et = np.stack(chans_t, 1)
            Xt = torch.tensor(Et, dtype=torch.float32)
            Xt = ((Xt - mu) / sd).permute(0, 1, 3, 2)
            with torch.no_grad():
                P.append(torch.sigmoid(m(Xt)).numpy())
        preds = np.vstack(P)
        mx = preds.max(1, keepdims=True)
        res = {}
        for rel in (0.7, 0.8):
            ps = [set(np.where(preds[i] >= rel * mx[i, 0])[0].tolist()) for i in range(len(preds))]
            b, a, f1, sz = metrics(Yte, ps)
            res[f"rel{rel}"] = {"both": round(b, 3), "any": round(a, 3),
                                "f1": round(f1, 3), "set": round(sz, 2)}
        tag = "3 通道(+突发性)" if use_spike else "2 通道(基线)"
        print(f"{tag:16s} rel0.8 全对 {res['rel0.8']['both']:.3f} 至少一个 {res['rel0.8']['any']:.3f} "
              f"F1 {res['rel0.8']['f1']:.3f} 报 {res['rel0.8']['set']:.2f}  ({time.time()-t0:.0f}s)")
        out[tag] = res

    (ROOT / "runs" / "mixture_spike.json").write_text(
        json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print("\n→ runs/mixture_spike.json")


if __name__ == "__main__":
    main()
