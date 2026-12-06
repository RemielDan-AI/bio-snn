"""混合任务训练 + 逐类分析：找出「哪几类总是报不出来」。

数据：tri/tei 配对（折内配对、训练/测试分开），8 带双通道（幅度+RMS），
      CNN(32/64/128, 平均⊕最大)，多标签 BCE + pos_weight=20，40 epoch。

输出：
  1) 总体：rel=0.8 的全对 / 至少一个 / F1 / 平均报数
  2) 逐类召回：该类出现在混合里时被报出的比例，以及它单独被漏掉的次数
  3) 最差 15 类（用于后续针对性补数据）

用法：python dev/exp_mixture_perclass.py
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
from exp_dual_channel import CNN2  # noqa: E402
from exp_mixture_hybrid import metrics  # noqa: E402

POS_W = 20.0
EPOCHS = 40


def main() -> None:
    classes, y, fold_of = load_esc()
    folds = official_folds(fold_of)
    nC = len(classes)
    Ec_a = np.load(ROOT / "runs" / "feat_energy8.npy")
    Ec_r = np.load(ROOT / "runs" / "power_mix.npz")["Ec"]
    am = np.load(ROOT / "runs" / "amp_mix_tri.npz")
    pm = np.load(ROOT / "runs" / "power_mix.npz")
    Ea_tr, Ea_te = am["Etr"], am["Ete"]
    Er_tr, Er_te = pm["Etr"], pm["Ete"]
    fm = np.load(ROOT / "runs" / "feat_mix_nch8.npz")
    tri, tei = fm["tri"], fm["tei"]
    Yte = [set([y[i], y[j]]) for i, j in tei]

    P = []
    t0 = time.time()
    for f, (tr, te) in enumerate(folds):
        use_tr = np.where(fold_of[tri[:, 0]] == f + 1)[0]
        use_te = np.where(fold_of[tei[:, 0]] == f + 1)[0]
        Ya = np.vstack([Ec_a[tr], Ea_tr[use_tr]])
        Yr = np.vstack([Ec_r[tr], Er_tr[use_tr]])
        Yt = np.vstack([np.eye(nC, dtype=np.float32)[y[tr]],
                        np.clip(np.eye(nC, dtype=np.float32)[[y[tri[k, 0]] for k in use_tr]]
                                + np.eye(nC, dtype=np.float32)[[y[tri[k, 1]] for k in use_tr]], 0, 1)])
        am_, asd = Ya.mean(), Ya.std()
        rm_, rsd = Yr.mean(), Yr.std()
        X = torch.tensor(np.stack([(Ya - am_) / (asd + 1e-6), (Yr - rm_) / (rsd + 1e-6)], 1),
                         dtype=torch.float32).permute(0, 1, 3, 2)
        Ytt = torch.tensor(Yt)
        torch.manual_seed(1000 + f)
        m = CNN2(nC, 2)
        opt = torch.optim.Adam(m.parameters(), lr=1e-3, weight_decay=1e-4)
        sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=EPOCHS)
        pw = torch.tensor([POS_W] * nC)
        for ep in range(EPOCHS):
            perm = torch.randperm(len(X))
            for i in range(0, len(perm), 64):
                ii = perm[i:i + 64]
                loss = nn.functional.binary_cross_entropy_with_logits(m(X[ii]), Ytt[ii], pos_weight=pw)
                opt.zero_grad(set_to_none=True)
                loss.backward()
                opt.step()
            sch.step()
        m.eval()
        Xt = torch.tensor(np.stack([(Ea_te[use_te] - am_) / (asd + 1e-6),
                                    (Er_te[use_te] - rm_) / (rsd + 1e-6)], 1),
                          dtype=torch.float32).permute(0, 1, 3, 2)
        with torch.no_grad():
            P.append(torch.sigmoid(m(Xt)).numpy())
        print(f"  fold {f+1} 完成 ({time.time()-t0:.0f}s)", flush=True)

    preds = np.vstack(P)
    mx = preds.max(1, keepdims=True)
    out = {}
    ps = [set(np.where(preds[i] >= 0.8 * mx[i, 0])[0].tolist()) for i in range(len(preds))]
    b, a, f1, sz = metrics(Yte, ps)
    out["overall_rel0p8"] = {"both": round(b, 3), "any": round(a, 3),
                             "f1": round(f1, 3), "set": round(sz, 2)}
    print(f"\n总体 rel=0.8：全对 {b:.3f}  至少一个 {a:.3f}  F1 {f1:.3f}  平均报 {sz:.2f}")

    # 逐类召回
    hit = defaultdict(int)
    tot = defaultdict(int)
    for s, p in zip(Yte, ps):
        for c in s:
            tot[c] += 1
            if c in p:
                hit[c] += 1
    rec = {classes[c]: (hit[c] / tot[c] if tot[c] else 0.0, tot[c]) for c in range(nC) if tot[c]}
    worst = sorted(rec.items(), key=lambda kv: kv[1][0])[:15]
    best = sorted(rec.items(), key=lambda kv: -kv[1][0])[:10]
    out["worst15"] = [{"class": k, "recall": round(v[0], 3), "count": v[1]} for k, v in worst]
    out["best10"] = [{"class": k, "recall": round(v[0], 3), "count": v[1]} for k, v in best]
    out["macro_recall"] = round(float(np.mean([v[0] for v in rec.values()])), 3)

    print(f"\n宏平均召回 {out['macro_recall']:.3f}")
    print("\n最差 15 类：")
    for k, v in worst:
        print(f"  {k:22s} 召回 {v[0]:.3f}  （出现 {v[1]} 次）")
    print("\n最好 10 类：")
    for k, v in best:
        print(f"  {k:22s} 召回 {v[0]:.3f}  （出现 {v[1]} 次）")

    (ROOT / "runs" / "mixture_perclass.json").write_text(
        json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print("\n→ runs/mixture_perclass.json")


if __name__ == "__main__":
    main()
