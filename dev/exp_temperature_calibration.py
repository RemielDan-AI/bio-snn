"""温度校准：让置信度数值变得可信，并检验验证判据是否因此变好。

做法（每折）：
  把训练折再切成 80% 训练 / 20% 校准
  在训练部分训练模型，在校准部分用 L-BFGS 拟合温度 T（最小化 NLL）
  在测试折上比较：准确率（不变）、NLL、ECE（期望校准误差）

然后重新扫验证判据 pB[A] ≥ τ，看校准后的「覆盖率—准确率」曲线是否更好。

用法：python dev/exp_temperature_calibration.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "dev"))
from official_eval import load_esc, official_folds  # noqa: E402
from exp_verify_second_half import build_features  # noqa: E402


def train_model(X, y, nC, epochs=120, hidden=256, seed=0):
    torch.manual_seed(seed)
    mu, sd = X.mean(0), X.std(0) + 1e-6
    A = torch.tensor((X - mu) / sd, dtype=torch.float32)
    yt = torch.tensor(y)
    m = nn.Sequential(nn.Linear(A.shape[1], hidden), nn.ReLU(), nn.Dropout(0.3),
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

    def logits(Z):
        t = torch.tensor((Z - mu) / sd, dtype=torch.float32)
        with torch.no_grad():
            return m(t)
    return logits


def fit_temperature(logits, y, max_iter=60):
    lg = logits.detach().clone()
    yt = torch.tensor(y)
    logT = torch.zeros(1, requires_grad=True)
    opt = torch.optim.LBFGS([logT], lr=0.1, max_iter=max_iter)
    nll = nn.CrossEntropyLoss()

    def closure():
        opt.zero_grad()
        loss = nll(lg / torch.exp(logT), yt)
        loss.backward()
        return loss
    opt.step(closure)
    return float(torch.exp(logT).item())


def ece(probs, y, bins=10):
    conf = probs.max(1)
    pred = probs.argmax(1)
    acc = (pred == y).astype(float)
    edges = np.linspace(0, 1, bins + 1)
    e = 0.0
    for i in range(bins):
        m = (conf > edges[i]) & (conf <= edges[i + 1])
        if m.sum() == 0:
            continue
        e += (m.mean()) * abs(acc[m].mean() - conf[m].mean())
    return float(e)


def main() -> None:
    classes, y, fold_of = load_esc()
    folds = official_folds(fold_of)
    nC = len(classes)
    PF = np.load(ROOT / "runs" / "feat_perframe.npy")
    ENV = np.load(ROOT / "runs" / "feat_frame_env12.npy")
    feats = {"A": build_features(PF, ENV, 0, 20),
             "C": build_features(PF, ENV, 20, 40),
             "B": build_features(PF, ENV, 0, 40)}

    rng = np.random.default_rng(0)
    probs_raw = {k: np.zeros((len(y), nC), dtype=np.float32) for k in feats}
    probs_cal = {k: np.zeros((len(y), nC), dtype=np.float32) for k in feats}
    temps = {k: [] for k in feats}

    for f, (tr, te) in enumerate(folds):
        idx = rng.permutation(len(tr))
        cut = int(len(idx) * 0.8)
        tr_a, tr_c = tr[idx[:cut]], tr[idx[cut:]]
        for k, X in feats.items():
            logits = train_model(X[tr_a], y[tr_a], nC, seed=1000 + f)
            T = fit_temperature(logits(X[tr_c]), y[tr_c])
            temps[k].append(round(T, 3))
            lt = logits(X[te])
            probs_raw[k][te] = torch.softmax(lt, 1).numpy()
            probs_cal[k][te] = torch.softmax(lt / T, 1).numpy()

    print("温度（每折）:", {k: v for k, v in temps.items()})
    out = {"temperature": temps}
    for k in feats:
        acc = float(np.mean(probs_raw[k].argmax(1) == y))
        nll_raw = float(-np.log(probs_raw[k][np.arange(len(y)), y] + 1e-9).mean())
        nll_cal = float(-np.log(probs_cal[k][np.arange(len(y)), y] + 1e-9).mean())
        e_raw, e_cal = ece(probs_raw[k], y), ece(probs_cal[k], y)
        out[k] = {"acc": round(acc, 4), "nll_raw": round(nll_raw, 3), "nll_cal": round(nll_cal, 3),
                  "ece_raw": round(e_raw, 4), "ece_cal": round(e_cal, 4)}
        print(f"{k}: 准确率 {acc:.3f}  NLL {nll_raw:.3f}→{nll_cal:.3f}  ECE {e_raw:.3f}→{e_cal:.3f}")

    # 用校准后的 pB[A] 重扫验证曲线
    pA = probs_cal["A"].argmax(1)
    rows = []
    for tau in np.arange(0.05, 0.96, 0.05):
        s = probs_cal["B"][np.arange(len(y)), pA]
        ok = s >= tau
        if ok.sum() == 0:
            continue
        rows.append({"tau": round(float(tau), 2), "coverage": round(float(ok.mean()), 3),
                     "acc_verified": round(float(np.mean(pA[ok] == y[ok])), 3)})
    out["verify_curve_calibrated"] = rows
    print("\n校准后的验证曲线（pB[A] ≥ τ）：")
    for r in rows:
        if abs(r["coverage"] - 0.52) < 0.06 or abs(r["coverage"] - 0.38) < 0.04:
            print(f"  τ={r['tau']:.2f} 覆盖 {r['coverage']:.3f} 确认后 {r['acc_verified']:.3f}")

    (ROOT / "runs" / "temperature_calibration.json").write_text(
        json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print("\n→ runs/temperature_calibration.json")


if __name__ == "__main__":
    main()
