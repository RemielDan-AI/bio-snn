"""v19（mel 流式）的温度校准：用 80/20 切分拟合温度，报告 ECE / NLL 前后变化。

做法（每折）：训练折再切 80% 训练 / 20% 校准，在训练部分训练模型，
在校准部分用 L-BFGS 拟合温度 T（最小化 NLL），在测试折上评估。

只校准 A'（第一印象）与 B'（全量，support 来源）。

用法：python dev/calibrate_v19.py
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
from exp_mel_cnn import HybridMel  # noqa: E402
from exp_verify_second_half import build_features  # noqa: E402

WIN = {"A": (0, 125, 0, 20), "B": (0, 250, 0, 40)}
EPOCHS = 20


def ece(probs, y, bins=10):
    conf, pred = probs.max(1), probs.argmax(1)
    acc = (pred == y).astype(float)
    edges = np.linspace(0, 1, bins + 1)
    e = 0.0
    for i in range(bins):
        m = (conf > edges[i]) & (conf <= edges[i + 1])
        if m.sum():
            e += m.mean() * abs(acc[m].mean() - conf[m].mean())
    return float(e)


def fit_T(logits, y):
    lg = logits.detach().clone()
    yt = torch.tensor(y)
    logT = torch.zeros(1, requires_grad=True)
    opt = torch.optim.LBFGS([logT], lr=0.1, max_iter=50)
    nll = nn.CrossEntropyLoss()

    def closure():
        opt.zero_grad()
        loss = nll(lg / torch.exp(logT), yt)
        loss.backward()
        return loss
    opt.step(closure)
    return float(torch.exp(logT).item())


def main() -> None:
    classes, y, fold_of = load_esc()
    folds = official_folds(fold_of)
    nC = len(classes)
    MEL = np.load(ROOT / "runs" / "mel64_8k.npy")
    PF = np.load(ROOT / "runs" / "feat_perframe.npy")
    ENV = np.load(ROOT / "runs" / "feat_frame_env12.npy")
    rng = np.random.default_rng(0)

    out = {}
    for k, (a, b, fa, fb) in WIN.items():
        Xs = build_features(PF, ENV, fa, fb)
        E = torch.tensor(MEL[:, None, :, a:b])
        raw = np.zeros((len(y), nC), dtype=np.float32)
        cal = np.zeros((len(y), nC), dtype=np.float32)
        temps = []
        t0 = time.time()
        for f, (tr, te) in enumerate(folds):
            idx = rng.permutation(len(tr))
            cut = int(len(idx) * 0.8)
            tr_a, tr_c = tr[idx[:cut]], tr[idx[cut:]]
            mu, sd = E[tr_a].mean(), E[tr_a].std() + 1e-6
            A = (E[tr_a] - mu) / sd
            sm, ss = Xs[tr_a].mean(0), Xs[tr_a].std(0) + 1e-6
            Xa = torch.tensor((Xs[tr_a] - sm) / ss, dtype=torch.float32)
            torch.manual_seed(1000 + f)
            m = HybridMel(Xs.shape[1], nC)
            opt = torch.optim.Adam(m.parameters(), lr=1e-3, weight_decay=1e-4)
            sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=EPOCHS)
            lf = nn.CrossEntropyLoss(label_smoothing=0.05)
            yt = torch.tensor(y[tr_a])
            for ep in range(EPOCHS):
                perm = torch.randperm(len(A))
                for i in range(0, len(perm), 64):
                    ii = perm[i:i + 64]
                    loss = lf(m(A[ii], Xa[ii]), yt[ii])
                    opt.zero_grad(set_to_none=True)
                    loss.backward()
                    opt.step()
                sch.step()
            m.eval()
            Ac = ((E[tr_c] - mu) / sd)
            Xc = torch.tensor((Xs[tr_c] - sm) / ss, dtype=torch.float32)
            At = ((E[te] - mu) / sd)
            Xt = torch.tensor((Xs[te] - sm) / ss, dtype=torch.float32)
            with torch.no_grad():
                lg_c = m(Ac, Xc)
                lg_t = m(At, Xt)
            T = fit_T(lg_c, y[tr_c])
            temps.append(round(T, 3))
            raw[te] = torch.softmax(lg_t, 1).numpy()
            cal[te] = torch.softmax(lg_t / T, 1).numpy()
        acc = float(np.mean(raw.argmax(1) == y))
        nll_r = float(-np.log(raw[np.arange(len(y)), y] + 1e-9).mean())
        nll_c = float(-np.log(cal[np.arange(len(y)), y] + 1e-9).mean())
        res = {"temperature": temps, "acc": round(acc, 4),
               "nll_raw": round(nll_r, 3), "nll_cal": round(nll_c, 3),
               "ece_raw": round(ece(raw, y), 4), "ece_cal": round(ece(cal, y), 4)}
        out[k] = res
        print(f"[{k}'] 温度 {temps}  acc {acc:.3f}  NLL {nll_r:.3f}→{nll_c:.3f}  "
              f"ECE {res['ece_raw']:.3f}→{res['ece_cal']:.3f}  ({time.time()-t0:.0f}s)", flush=True)

    (ROOT / "runs" / "calibration_v19.json").write_text(
        json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print("→ runs/calibration_v19.json")


if __name__ == "__main__":
    main()
