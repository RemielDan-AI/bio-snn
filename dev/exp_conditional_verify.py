"""条件验证：不再让 C 独立重判，而是专门回答「第一印象对不对」。

思路（对应人脑的「去确认」而不是「再判一遍」）：
  1. 前 2.5 秒 → A 给出第一印象 k
  2. 后 2.5 秒 → 训练一个**二分类验证器** V：
        输入 = [后半段特征 (378), one-hot(k) (50)]
        输出 = P(A 的判断是对的 | 后半段证据)
     训练标签 z = (k == 真实类别)（在训练折上用 A 的预测生成）
  3. 推断：z_hat ≥ τ → 确认 k；否则回退到全量模型 B

对照：
  pB[A]（全量后验给第一印象的分数，当前默认）
  独立重判 C
  条件验证器 V ← 本次

用法：python dev/exp_conditional_verify.py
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


def train_clf(X, y, nC, epochs=120, hidden=256, seed=0):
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

    def fwd(Z):
        t = torch.tensor((Z - mu) / sd, dtype=torch.float32)
        with torch.no_grad():
            return torch.softmax(m(t), 1).numpy()
    return fwd


def train_verifier(X, z, epochs=120, hidden=256, seed=0):
    torch.manual_seed(seed)
    mu, sd = X.mean(0), X.std(0) + 1e-6
    A = torch.tensor((X - mu) / sd, dtype=torch.float32)
    zt = torch.tensor(z, dtype=torch.float32)
    m = nn.Sequential(nn.Linear(A.shape[1], hidden), nn.ReLU(), nn.Dropout(0.3),
                      nn.Linear(hidden, 1))
    opt = torch.optim.Adam(m.parameters(), lr=1e-3, weight_decay=1e-3)
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    lf = nn.BCEWithLogitsLoss()
    for ep in range(epochs):
        perm = torch.randperm(len(A))
        for i in range(0, len(perm), 128):
            ii = perm[i:i + 128]
            loss = lf(m(A[ii]).squeeze(-1), zt[ii])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
        sch.step()
    m.eval()

    def fwd(Z):
        t = torch.tensor((Z - mu) / sd, dtype=torch.float32)
        with torch.no_grad():
            return torch.sigmoid(m(t).squeeze(-1)).numpy()
    return fwd


def auc(score, label):
    order = np.argsort(score)
    ranks = np.empty(len(score), dtype=float)
    ranks[order] = np.arange(1, len(score) + 1)
    n1 = label.sum()
    n0 = len(label) - n1
    if n1 == 0 or n0 == 0:
        return float("nan")
    return float((ranks[label == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def main() -> None:
    classes, y, fold_of = load_esc()
    folds = official_folds(fold_of)
    nC = len(classes)
    PF = np.load(ROOT / "runs" / "feat_perframe.npy")
    ENV = np.load(ROOT / "runs" / "feat_frame_env12.npy")
    XA = build_features(PF, ENV, 0, 20)
    XC = build_features(PF, ENV, 20, 40)
    XB = build_features(PF, ENV, 0, 40)

    predA = np.zeros(len(y), dtype=int)
    predB = np.zeros(len(y), dtype=int)
    pBA = np.zeros(len(y))
    vscore = np.zeros(len(y))

    for f, (tr, te) in enumerate(folds):
        # A：训练折 → 第一印象
        fA = train_clf(XA[tr], y[tr], nC, seed=1000 + f)
        pA_tr = fA(XA[tr])
        k_tr = pA_tr.argmax(1)
        pA_te = fA(XA[te])
        predA[te] = pA_te.argmax(1)

        # B：全量
        fB = train_clf(XB[tr], y[tr], nC, seed=2000 + f)
        pB_te = fB(XB[te])
        predB[te] = pB_te.argmax(1)
        pBA[te] = pB_te[np.arange(len(te)), predA[te]]

        # 条件验证器：输入 = 后半段特征 + one-hot(k)
        def attach(X, k):
            oh = np.zeros((len(k), nC), dtype=np.float32)
            oh[np.arange(len(k)), k] = 1
            return np.hstack([X, oh])

        z_tr = (k_tr == y[tr]).astype(np.float32)
        fV = train_verifier(attach(XC[tr], k_tr), z_tr, seed=3000 + f)
        vscore[te] = fV(attach(XC[te], predA[te]))

    accA = float(np.mean(predA == y))
    accB = float(np.mean(predB == y))
    correct = (predA == y).astype(int)
    print(f"A {accA:.3f}   B {accB:.3f}   「A 对」的先验比例 {correct.mean():.3f}")
    print(f"验证器 AUC: 条件验证 {auc(vscore, correct):.3f}   pB[A] {auc(pBA, correct):.3f}")

    out = {"accA": round(accA, 4), "accB": round(accB, 4),
           "auc_conditional": round(auc(vscore, correct), 4),
           "auc_pBA": round(auc(pBA, correct), 4)}
    for name, s in (("conditional", vscore), ("pB[A]", pBA)):
        rows = []
        for tau in np.arange(0.1, 0.96, 0.05):
            ok = s >= tau
            if ok.sum() == 0:
                continue
            rows.append({"tau": round(float(tau), 2), "coverage": round(float(ok.mean()), 3),
                         "acc": round(float(np.mean(predA[ok] == y[ok])), 3),
                         "policyB": round(float(np.mean(np.where(ok, predA, predB) == y)), 3)})
        out[name] = rows
    print("\n覆盖率-准确率（确认后 → 用 A；否则用 B）")
    print(f"{'验证器':>12s} {'τ':>5s} {'覆盖':>6s} {'确认后':>7s} {'整体':>6s}")
    for name in ("conditional", "pB[A]"):
        for r in out[name]:
            if abs(r["coverage"] - 0.5) < 0.06 or abs(r["coverage"] - 0.38) < 0.05:
                print(f"{name:>12s} {r['tau']:5.2f} {r['coverage']:6.3f} {r['acc']:7.3f} {r['policyB']:6.3f}")

    (ROOT / "runs" / "conditional_verify.json").write_text(
        json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print("\n→ runs/conditional_verify.json")


if __name__ == "__main__":
    main()
