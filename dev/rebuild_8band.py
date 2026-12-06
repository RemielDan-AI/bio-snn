"""把默认输入改为 8 频带，并重跑完整基线（单源 + 混合）。

配置（新的官方默认）：
  N=330、L=0.65、n_ch=8（geomspace 100–3500）、n_frames=40
  drive=2.0、syn=1.0、field=0.5、STDP A+=0.4/A−=0.2（Δw 每样本重置）
  读出：多标签 MLP-512 + BCE + pos_weight=20 + 余弦 LR

产出：
  1) 单源 50 类准确率（官方 5 折）
  2) 混合 K=2：第一输出正确 / 前二至少一个 / rel 阈值至少一个
  3) models/core50-8band.pt（含配置与词表）

用法：python dev/rebuild_8band.py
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
from official_eval import load_esc, official_folds  # noqa: E402
from run_eval import load_temporal  # noqa: E402
from exp_fast_stdp import FastSTDPNet, NF, FIELD  # noqa: E402
from exp_fullband import NetBand, load_wav_sr, run_one  # noqa: E402

ESC = ROOT.parent / "audio-cnn" / "data" / "ESC-50-master"
SR = 8000
NCH = 8
N, L = 330, (330 / 1200.0) ** (1 / 3)
DG, SG, AP, AM = 2.0, 1.0, 0.4, 0.2
POS_W = 20.0
REL = 0.7


def mix_two(a, b):
    n = min(len(a), len(b))
    return a[:n] / (np.sqrt((a[:n] ** 2).mean()) + 1e-9) + \
        b[:n] / (np.sqrt((b[:n] ** 2).mean()) + 1e-9)


def featurize(net, temporal, wavs):
    return np.array([np.concatenate([run_one(net, w), temporal(w, n_frames=NF)]) for w in wavs],
                    dtype=np.float32)


def train_bce(X, Y, nC, epochs=150, seed=1000, pos_w=POS_W):
    torch.manual_seed(seed)
    mu, sd = X.mean(0), X.std(0) + 1e-6
    A = torch.tensor((X - mu) / sd, dtype=torch.float32)
    Yt = torch.tensor(Y, dtype=torch.float32)
    m = nn.Sequential(nn.Linear(A.shape[1], 512), nn.ReLU(), nn.Dropout(0.3),
                      nn.Linear(512, nC))
    opt = torch.optim.Adam(m.parameters(), lr=1e-3, weight_decay=1e-3)
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    pw = torch.tensor([pos_w] * nC, dtype=torch.float32)
    for ep in range(epochs):
        perm = torch.randperm(len(A))
        for i in range(0, len(perm), 128):
            ii = perm[i:i + 128]
            loss = nn.functional.binary_cross_entropy_with_logits(m(A[ii]), Yt[ii], pos_weight=pw)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
        sch.step()
    m.eval()
    return m, mu, sd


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
    temporal = load_temporal(ESC)["temporal_feats"]
    net = NetBand(n=N, n_ch=NCH, L=L, seed=1, sr=SR, fmin=100, fmax=3500)

    cache_clean = ROOT / "runs" / f"feat_nch{NCH}.npz"
    cache_mix = ROOT / "runs" / f"feat_mix_nch{NCH}.npz"
    t0 = time.time()
    if cache_clean.exists():
        Fc = np.load(cache_clean)["F"]
    else:
        Fc = np.array([run_one(net, w) for w in W], dtype=np.float32)
        np.savez_compressed(cache_clean, F=Fc)
    Xc = np.hstack([Fc, np.array([temporal(w, n_frames=NF) for w in W], dtype=np.float32)])
    print(f"单源特征 {Xc.shape} ({time.time()-t0:.0f}s)")

    if cache_mix.exists():
        d = np.load(cache_mix)
        Xtr_m, Ytr_m, Xte_m, Yte_m = d["Xtr"], d["Ytr"], d["Xte"], d["Yte"]
        tr_i, te_i = d["tri"], d["tei"]
    else:
        rng = np.random.default_rng(5)
        Xtr_m, Ytr_m, Xte_m, Yte_m, tr_i, te_i = [], [], [], [], [], []
        t1 = time.time()
        for f, (tr, te) in enumerate(folds):
            for group, Xs, Ys, Is in ((tr, Xtr_m, Ytr_m, tr_i), (te, Xte_m, Yte_m, te_i)):
                perm = rng.permutation(len(group))
                for a in range(0, len(perm) - 1, 2):
                    i, j = group[perm[a]], group[perm[a + 1]]
                    if y[i] == y[j]:
                        continue
                    x = mix_two(W[i], W[j])
                    Xs.append(np.concatenate([run_one(net, x), temporal(x, n_frames=NF)]))
                    Ys.append(np.eye(nC, dtype=np.float32)[[y[i], y[j]]].sum(0))
                    Is.append((i, j))
            print(f"  fold {f+1} 混合特征 ({time.time()-t1:.0f}s)")
        Xtr_m, Ytr_m = np.array(Xtr_m, np.float32), np.array(Ytr_m, np.float32)
        Xte_m, Yte_m = np.array(Xte_m, np.float32), np.array(Yte_m, np.float32)
        tr_i, te_i = np.array(tr_i), np.array(te_i)
        np.savez_compressed(cache_mix, Xtr=Xtr_m, Ytr=Ytr_m, Xte=Xte_m, Yte=Yte_m,
                            tri=tr_i, tei=te_i)

    ftr = fold_of[tr_i[:, 0]]
    fte = fold_of[te_i[:, 0]]
    srcs = [set(np.where(Yte_m[fte == f][i] > 0)[0].tolist())
            for f in range(1, 6) for i in range((fte == f).sum())]

    single, top1, top2any, anyr, both = [], [], [], [], []
    for f, (tr, te) in enumerate(folds):
        Xtr = np.vstack([Xc[tr], Xtr_m[ftr == f + 1]])
        Ytr = np.vstack([np.eye(nC, dtype=np.float32)[y[tr]], Ytr_m[ftr == f + 1]])
        m, mu, sd = train_bce(Xtr, Ytr, nC, seed=1000 + f)
        with torch.no_grad():
            pc = torch.sigmoid(m(torch.tensor((Xc[te] - mu) / sd, dtype=torch.float32))).numpy()
            pm = torch.sigmoid(m(torch.tensor((Xte_m[fte == f + 1] - mu) / sd,
                                              dtype=torch.float32))).numpy()
        single.append(float(np.mean(pc.argmax(1) == y[te])))
        s = srcs[int(np.where(fte == f + 1)[0][0]):int(np.where(fte == f + 1)[0][0]) + (fte == f + 1).sum()]
        a1 = pm.argmax(1)
        top1.append(float(np.mean([a1[i] in s[i] for i in range(len(s))])))
        t2 = np.argsort(-pm, axis=1)[:, :2]
        top2any.append(float(np.mean([len(set(t2[i]) & s[i]) >= 1 for i in range(len(s))])))
        mx = pm.max(1, keepdims=True)
        preds = [set(np.where(pm[i] >= REL * mx[i, 0])[0].tolist()) for i in range(len(pm))]
        anyr.append(float(np.mean([len(s[i] & preds[i]) >= 1 for i in range(len(s))])))
        both.append(float(np.mean([s[i] <= preds[i] for i in range(len(s))])))

    out = {"config": {"N": N, "n_ch": NCH, "L": round(L, 3), "n_frames": NF,
                      "drive": DG, "syn": SG, "A_plus": AP, "A_minus": AM,
                      "readout": f"MLP-512 BCE pos_weight={POS_W}", "rel": REL},
           "single_acc": round(float(np.mean(single)), 4),
           "mix_top1": round(float(np.mean(top1)), 4),
           "mix_top2_any": round(float(np.mean(top2any)), 4),
           "mix_rel_any": round(float(np.mean(anyr)), 4),
           "mix_rel_both": round(float(np.mean(both)), 4)}
    print(json.dumps(out, ensure_ascii=False, indent=2))

    # 用全部数据训一个可部署模型
    Xall = np.vstack([Xc, Xtr_m])
    Yall = np.vstack([np.eye(nC, dtype=np.float32)[y], Ytr_m])
    m, mu, sd = train_bce(Xall, Yall, nC, seed=0)
    torch.save({"state_dict": m.state_dict(), "mu": mu, "sd": sd, "classes": classes,
                "config": out["config"], "meta": out}, ROOT / "models" / "core50-8band.pt")
    print("已保存 models/core50-8band.pt")

    (ROOT / "runs" / "baseline_8band.json").write_text(
        json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
