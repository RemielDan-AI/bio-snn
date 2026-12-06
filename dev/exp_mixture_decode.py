"""混合任务的解码与训练配比优化（特征已缓存，纯训练+解码，秒级/折）。

训练：干净 + 配对混合，多标签 BCE
解码：三种可选
  rel_t   报所有 p ≥ t × max(p)（t = 0.3~0.8）
  topk    只报前 k 个（k = 1~3）
混合配比：mix_weight ∈ {1, 2, 4}（把混合样本重复几遍，提高混合召回）

输出：单源准确率、混合全中/至少一个/F1/集合大小，给出可用工作点。

用法：python dev/exp_mixture_decode.py
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "dev"))
from official_eval import load_esc, official_folds  # noqa: E402

ESC = ROOT.parent / "audio-cnn" / "data" / "ESC-50-master"


def train_bce(X, Y, nC, epochs=150, seed=1000):
    torch.manual_seed(seed)
    mu, sd = X.mean(0), X.std(0) + 1e-6
    A = torch.tensor((X - mu) / sd, dtype=torch.float32)
    Yt = torch.tensor(Y, dtype=torch.float32)
    m = nn.Sequential(nn.Linear(A.shape[1], 512), nn.ReLU(), nn.Dropout(0.3),
                      nn.Linear(512, nC))
    opt = torch.optim.Adam(m.parameters(), lr=1e-3, weight_decay=1e-3)
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    lf = nn.BCEWithLogitsLoss()
    for ep in range(epochs):
        perm = torch.randperm(len(A))
        for i in range(0, len(perm), 128):
            ii = perm[i:i + 128]
            loss = lf(m(A[ii]), Yt[ii])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
        sch.step()
    m.eval()
    return m, mu, sd


def metrics(srcs, preds):
    both = float(np.mean([srcs[i] <= preds[i] for i in range(len(srcs))]))
    anyr = float(np.mean([len(srcs[i] & preds[i]) >= 1 for i in range(len(srcs))]))
    tp = sum(len(srcs[i] & preds[i]) for i in range(len(srcs)))
    fp = sum(len(preds[i] - srcs[i]) for i in range(len(srcs)))
    fn = sum(len(srcs[i] - preds[i]) for i in range(len(srcs)))
    f1 = 2 * tp / max(2 * tp + fp + fn, 1)
    return both, anyr, f1, float(np.mean([len(p) for p in preds]))


def main() -> None:
    classes, y, fold_of = load_esc(ESC / "meta" / "esc50.csv")
    folds = official_folds(fold_of)
    nC = len(classes)
    Xc = np.load(ROOT / "runs" / "feat_best330.npz")["X"]
    d = np.load(ROOT / "runs" / "feat_mixture_pairs.npz")
    Xtr_m, Ytr_m, Xte_m, Yte_m = d["Xtr"], d["Ytr"], d["Xte"], d["Yte"]
    ftr = fold_of[d["tri"][:, 0]]
    fte = fold_of[d["tei"][:, 0]]
    srcs_by_fold = {f: [set(np.where(Yte_m[fte == f][i] > 0)[0].tolist())
                        for i in range((fte == f).sum())] for f in range(1, 6)}

    out = {}
    for mw in (1, 2, 4):
        t0 = time.time()
        clean_p, mix_p, clean_y = [], [], []
        for f, (tr, te) in enumerate(folds):
            Xtr = np.vstack([Xc[tr]] + [Xtr_m[ftr == f + 1]] * mw)
            Ytr = np.vstack([np.eye(nC, dtype=np.float32)[y[tr]]] +
                            [Ytr_m[ftr == f + 1]] * mw)
            m, mu, sd = train_bce(Xtr, Ytr, nC, seed=1000 + f)
            with torch.no_grad():
                pc = torch.sigmoid(m(torch.tensor((Xc[te] - mu) / sd,
                                                  dtype=torch.float32))).numpy()
                pm = torch.sigmoid(m(torch.tensor((Xte_m[fte == f + 1] - mu) / sd,
                                                  dtype=torch.float32))).numpy()
            clean_p.append(pc)
            mix_p.append(pm)
            clean_y.append(y[te])
        clean_p = np.vstack(clean_p)
        clean_y = np.concatenate(clean_y)
        mix_p = np.vstack(mix_p)
        srcs = [srcs_by_fold[f][i] for f in range(1, 6) for i in range(len(srcs_by_fold[f]))]
        single = float(np.mean(clean_p.argmax(1) == clean_y))

        rows = {}
        for t in (0.3, 0.4, 0.5, 0.6, 0.7, 0.8):
            mx = mix_p.max(1, keepdims=True)
            preds = [set(np.where(mix_p[i] >= t * mx[i, 0])[0].tolist()) for i in range(len(mix_p))]
            rows[f"rel{t}"] = metrics(srcs, preds)
        for k in (1, 2, 3):
            preds = [set(np.argsort(-mix_p[i])[:k].tolist()) for i in range(len(mix_p))]
            rows[f"top{k}"] = metrics(srcs, preds)
        out[mw] = {"single_acc": round(single, 4),
                   "decode": {k: {"both": round(v[0], 3), "any": round(v[1], 3),
                                  "f1": round(v[2], 3), "set": round(v[3], 2)}
                              for k, v in rows.items()}}
        print(f"mix_weight={mw}  单源 {single:.3f}  ({time.time()-t0:.0f}s)")
        for k, v in out[mw]["decode"].items():
            print(f"   {k:7s} 全中 {v['both']:.3f}  至少一个 {v['any']:.3f}  "
                  f"F1 {v['f1']:.3f}  集合 {v['set']:.2f}")

    (ROOT / "runs" / "mixture_decode.json").write_text(
        json.dumps({str(k): v for k, v in out.items()}, ensure_ascii=False, indent=2),
        encoding="utf-8")
    print("\n→ runs/mixture_decode.json")


if __name__ == "__main__":
    main()
