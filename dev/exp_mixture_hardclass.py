"""针对低召回类别的训练改进：对包含「难类」的混合对做过采样。

依据 runs/mixture_perclass.json 的逐类召回（最差 15 类）：
  过采样权重 w = 1 + alpha · [该对包含任一难类]     alpha 扫 0 / 1 / 2
评测：总体（全对/至少一个/F1）+ 难类召回 vs 其余类召回。

特征沿用 8 带双通道 40 帧（已缓存），训练 40 epoch。

用法：python dev/exp_mixture_hardclass.py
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
    nC = len(classes)
    folds = official_folds(fold_of)
    ci = {c: i for i, c in enumerate(classes)}

    hard_names = [d["class"] for d in
                  json.loads((ROOT / "runs" / "mixture_perclass.json").read_text(encoding="utf-8"))["worst15"]]
    hard = np.zeros(nC, bool)
    for n in hard_names:
        hard[ci[n]] = True
    print(f"难类 {len(hard_names)} 个：{hard_names[:6]} ...")

    Ec_a = np.load(ROOT / "runs" / "feat_energy8.npy")
    Ec_r = np.load(ROOT / "runs" / "power_mix.npz")["Ec"]
    am = np.load(ROOT / "runs" / "amp_mix_tri.npz")
    pm = np.load(ROOT / "runs" / "power_mix.npz")
    fm = np.load(ROOT / "runs" / "feat_mix_nch8.npz")
    tri, tei = fm["tri"], fm["tei"]
    Yte = [set([y[i], y[j]]) for i, j in tei]
    pair_hard = hard[[y[i] for i, _ in tri]] | hard[[y[j] for _, j in tri]]
    print(f"训练对中含难类的比例 {pair_hard.mean():.2%}")

    out = {}
    for alpha in (0.0, 1.0, 2.0):
        P = []
        t0 = time.time()
        for f, (tr, te) in enumerate(folds):
            use_tr = np.where(fold_of[tri[:, 0]] == f + 1)[0]
            use_te = np.where(fold_of[tei[:, 0]] == f + 1)[0]
            Ya = np.vstack([Ec_a[tr], am["Etr"][use_tr]])
            Yr = np.vstack([Ec_r[tr], pm["Etr"][use_tr]])
            Yt = np.vstack([np.eye(nC, dtype=np.float32)[y[tr]],
                            np.clip(np.eye(nC, dtype=np.float32)[[y[tri[k, 0]] for k in use_tr]]
                                    + np.eye(nC, dtype=np.float32)[[y[tri[k, 1]] for k in use_tr]], 0, 1)])
            w_sample = np.ones(len(Yt), dtype=np.float32)
            if alpha > 0:
                hard_rows = np.concatenate([np.zeros(len(tr), bool), pair_hard[use_tr]])
                w_sample[hard_rows] = 1.0 + alpha
            am_, asd = Ya.mean(), Ya.std()
            rm_, rsd = Yr.mean(), Yr.std()
            X = torch.tensor(np.stack([(Ya - am_) / (asd + 1e-6), (Yr - rm_) / (rsd + 1e-6)], 1),
                             dtype=torch.float32).permute(0, 1, 3, 2)
            Ytt = torch.tensor(Yt)
            ww = torch.tensor(w_sample / w_sample.sum() * len(w_sample))
            torch.manual_seed(1000 + f)
            m = CNN2(nC, 2)
            opt = torch.optim.Adam(m.parameters(), lr=1e-3, weight_decay=1e-4)
            sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=EPOCHS)
            pw = torch.tensor([POS_W] * nC)
            for ep in range(EPOCHS):
                perm = torch.multinomial(ww, len(ww), replacement=True)
                for i in range(0, len(perm), 64):
                    ii = perm[i:i + 64]
                    loss = nn.functional.binary_cross_entropy_with_logits(
                        m(X[ii]), Ytt[ii], pos_weight=pw, reduction="none").mean(1)
                    loss = (loss * ww[ii]).mean()
                    opt.zero_grad(set_to_none=True)
                    loss.backward()
                    opt.step()
                sch.step()
            m.eval()
            Xt = torch.tensor(np.stack([(am["Ete"][use_te] - am_) / (asd + 1e-6),
                                        (pm["Ete"][use_te] - rm_) / (rsd + 1e-6)], 1),
                              dtype=torch.float32).permute(0, 1, 3, 2)
            with torch.no_grad():
                P.append(torch.sigmoid(m(Xt)).numpy())
        preds = np.vstack(P)
        mx = preds.max(1, keepdims=True)
        ps = [set(np.where(preds[i] >= 0.8 * mx[i, 0])[0].tolist()) for i in range(len(preds))]
        b, a, f1, sz = metrics(Yte, ps)
        hit, tot = defaultdict(int), defaultdict(int)
        for s, p in zip(Yte, ps):
            for c in s:
                tot[c] += 1
                hit[c] += int(c in p)
        rec_h = np.mean([hit[c] / tot[c] for c in range(nC) if tot[c] and hard[c]])
        rec_e = np.mean([hit[c] / tot[c] for c in range(nC) if tot[c] and not hard[c]])
        out[f"alpha{alpha}"] = {"both": round(b, 3), "any": round(a, 3), "f1": round(f1, 3),
                                "set": round(sz, 2), "recall_hard": round(float(rec_h), 3),
                                "recall_rest": round(float(rec_e), 3)}
        print(f"alpha={alpha:.1f}  全对 {b:.3f} 至少一个 {a:.3f} F1 {f1:.3f} 报 {sz:.2f}  "
              f"| 难类召回 {rec_h:.3f}  其余 {rec_e:.3f}  ({time.time()-t0:.0f}s)", flush=True)
    (ROOT / "runs" / "mixture_hardclass.json").write_text(
        json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print("\n→ runs/mixture_hardclass.json")


if __name__ == "__main__":
    main()
