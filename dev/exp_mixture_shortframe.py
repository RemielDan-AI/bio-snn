"""针对低召回类别的改进：把帧长从 125 ms 缩到 20 ms（保护瞬态）。

诊断（上一轮逐类召回）：最差的都是**瞬态类**——
glass_breaking 0.175、mouse_click 0.225、sneezing 0.250、car_horn 0.325。
原因：125 ms 一帧把 50~80 ms 的瞬态平均掉了。

改法：8 带 × **250 帧（20 ms/帧）**，仍是「线性功率」表示（保住可加性），
CNN 输入 (2, 8, 250)，平均⊕最大池化。

对照：现有 40 帧（125 ms）版本 → 全对 0.214 / 宏召回 0.520。

用法：python dev/exp_mixture_shortframe.py [--frames 250]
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
SR, NCH = 8000, 8
FREQS = np.geomspace(100, 3500, NCH)
POS_W = 20.0


def mix_two(a, b):
    n = min(len(a), len(b))
    return a[:n] / (np.sqrt((a[:n] ** 2).mean()) + 1e-9) + \
        b[:n] / (np.sqrt((b[:n] ** 2).mean()) + 1e-9)


def feats(wav, frames):
    seg = len(wav) // frames
    amp = np.zeros((frames, NCH), dtype=np.float32)
    rms = np.zeros((frames, NCH), dtype=np.float32)
    for c, f0 in enumerate(FREQS):
        lo = max(20.0, f0 * 0.7) / (SR / 2)
        hi = min(SR / 2 - 1, f0 * 1.4) / (SR / 2)
        if lo >= hi:
            continue
        bb, aa = butter(2, [lo, hi], btype="band")
        f = filtfilt(bb, aa, wav)
        for t in range(frames):
            s = f[t * seg:(t + 1) * seg]
            if len(s):
                amp[t, c] = np.abs(s).mean()
                rms[t, c] = (s ** 2).mean()
    return np.log1p(amp * 100), np.log1p(rms * 100)


def main() -> None:
    frames = 250
    if "--frames" in sys.argv:
        frames = int(sys.argv[sys.argv.index("--frames") + 1])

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

    cache = ROOT / "runs" / f"sf_feats_{frames}.npz"
    if cache.exists():
        d = np.load(cache)
        C_a, C_r, T_a, T_r, Y, FF, GG = (d["Ca"], d["Cr"], d["Ta"], d["Tr"],
                                         d["Y"], d["fold"], d["grp"])
        print(f"复用特征 {C_a.shape} / {T_a.shape}")
    else:
        rng = np.random.default_rng(7)
        C_a, C_r = [], []
        for w in W:
            a, r = feats(w, frames)
            C_a.append(a); C_r.append(r)
        C_a, C_r = np.array(C_a, dtype=np.float32), np.array(C_r, dtype=np.float32)
        T_a, T_r, Y, FF, GG = [], [], [], [], []
        t0 = time.time()
        for f, (tr, te) in enumerate(folds):
            for gi, group in enumerate((tr, te)):
                perm = rng.permutation(len(group))
                for k in range(0, len(perm) - 1, 2):
                    i, j = group[perm[k]], group[perm[k + 1]]
                    if y[i] == y[j]:
                        continue
                    x = mix_two(W[i], W[j])
                    a, r = feats(x, frames)
                    T_a.append(a); T_r.append(r)
                    lab = np.zeros(nC, dtype=np.float32); lab[[y[i], y[j]]] = 1
                    Y.append(lab); FF.append(f + 1); GG.append(gi)
            print(f"  fold {f+1} ({time.time()-t0:.0f}s)", flush=True)
        T_a, T_r = np.array(T_a, dtype=np.float32), np.array(T_r, dtype=np.float32)
        Y, FF, GG = np.array(Y), np.array(FF), np.array(GG)
        np.savez_compressed(cache, Ca=C_a, Cr=C_r, Ta=T_a, Tr=T_r, Y=Y, fold=FF, grp=GG)

    P = []
    t0 = time.time()
    for f, (tr, te) in enumerate(folds):
        use_tr = np.where((FF == f + 1) & (GG == 0))[0]
        use_te = np.where((FF == f + 1) & (GG == 1))[0]
        Ya = np.concatenate([C_a[tr], T_a[use_tr]], 0)
        Yr = np.concatenate([C_r[tr], T_r[use_tr]], 0)
        Yt = np.vstack([np.eye(nC, dtype=np.float32)[y[tr]], Y[use_tr]])
        am_, asd = Ya.mean(), Ya.std()
        rm_, rsd = Yr.mean(), Yr.std()
        X = torch.tensor(np.stack([(Ya - am_) / (asd + 1e-6), (Yr - rm_) / (rsd + 1e-6)], 1),
                         dtype=torch.float32).permute(0, 1, 3, 2)
        Ytt = torch.tensor(Yt)
        torch.manual_seed(5000 + f)
        m = CNN2(nC, 2)
        opt = torch.optim.Adam(m.parameters(), lr=1e-3, weight_decay=1e-4)
        sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=30)
        pw = torch.tensor([POS_W] * nC)
        for ep in range(30):
            perm = torch.randperm(len(X))
            for i in range(0, len(perm), 64):
                ii = perm[i:i + 64]
                loss = nn.functional.binary_cross_entropy_with_logits(m(X[ii]), Ytt[ii], pos_weight=pw)
                opt.zero_grad(set_to_none=True)
                loss.backward()
                opt.step()
            sch.step()
        m.eval()
        Xt = torch.tensor(np.stack([(T_a[use_te] - am_) / (asd + 1e-6),
                                    (T_r[use_te] - rm_) / (rsd + 1e-6)], 1),
                          dtype=torch.float32).permute(0, 1, 3, 2)
        with torch.no_grad():
            P.append(torch.sigmoid(m(Xt)).numpy())
        print(f"  train fold {f+1} ({time.time()-t0:.0f}s)", flush=True)

    preds = np.vstack(P)
    Yte = [set(np.where(Y[k] > 0)[0].tolist()) for k in np.where(GG == 1)[0]]
    mx = preds.max(1, keepdims=True)
    out = {"frames": frames}
    for rel in (0.6, 0.7, 0.8):
        ps = [set(np.where(preds[i] >= rel * mx[i, 0])[0].tolist()) for i in range(len(preds))]
        b, a, f1, sz = metrics(Yte, ps)
        out[f"rel{rel}"] = {"both": round(b, 3), "any": round(a, 3),
                            "f1": round(f1, 3), "set": round(sz, 2)}
        print(f"rel={rel}: 全对 {b:.3f} 至少一个 {a:.3f} F1 {f1:.3f} 报 {sz:.2f}")

    ps = [set(np.where(preds[i] >= 0.8 * mx[i, 0])[0].tolist()) for i in range(len(preds))]
    hit, tot = defaultdict(int), defaultdict(int)
    for s, p in zip(Yte, ps):
        for c in s:
            tot[c] += 1
            hit[c] += int(c in p)
    rec = {classes[c]: (hit[c] / tot[c], tot[c]) for c in range(nC) if tot[c]}
    out["macro_recall"] = round(float(np.mean([v[0] for v in rec.values()])), 3)
    worst = sorted(rec.items(), key=lambda kv: kv[1][0])[:10]
    out["worst10"] = [{"class": k, "recall": round(v[0], 3)} for k, v in worst]
    print(f"宏平均召回 {out['macro_recall']:.3f}")
    print("最差 10 类：", [(k, round(v[0], 3)) for k, v in worst])
    (ROOT / "runs" / "mixture_shortframe.json").write_text(
        json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print("→ runs/mixture_shortframe.json")


if __name__ == "__main__":
    main()
