"""第一印象 + 后半段验证：两阶段决策。

你的观察：
  人听到「沙沙声」很快就有了判断（第一印象），
  剩下的时间不是在重新判断，而是在**确认**（去看看是否真的在下雨）。

实验：
  模型 A：只用前 2.5 秒          → 第一印象
  模型 C：只用后 2.5 秒          → 独立的第二份证据
  模型 B：用完整 5 秒            → 全量证据

三种策略（官方 5 折）：
  1) 只用 A                      —— 纯第一印象
  2) A 与 C 一致就确认，否则用 B  —— 你的设想（验证后才下结论）
  3) A 与 C 不一致就弃权          —— 高精度模式

同时统计：
  A 与 C 的一致率、一致时的准确率、不一致时谁对、
  B 在 A 与 C 不一致时能否救回来。

用法：python dev/exp_verify_second_half.py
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
from exp_realtime_temporal import temporal_incremental  # noqa: E402

ESC = ROOT.parent / "audio-cnn" / "data" / "ESC-50-master"
NF = 40


def build_features(PF, ENV, a, b):
    """用第 a..b 帧（不含 b）构造特征：累计计数 + 增量时间统计。"""
    Xc = PF[:, a:b].sum(1)
    Xi = []
    for i in range(len(ENV)):
        e = ENV[i, a:b]
        feat = []
        for k in range(e.shape[1]):
            v = e[:, k]
            mu = v.mean()
            sd = v.std()
            cv = sd / (mu + 1e-6)
            rng = v.max() - v.min()
            s = v - v.mean()
            if len(s) > 2:
                ac = np.correlate(s, s, "full")[len(s) - 1:]
                ac = ac / (ac[0] + 1e-9)
                peak = ac[1:10].max() if len(ac) > 10 else 0.0
            else:
                peak = 0.0
            feat.extend([mu, cv, rng, peak])
        Xi.append(feat)
    return np.hstack([Xc, np.array(Xi, dtype=np.float32)]).astype(np.float32)


def train_predict(X, y, folds, nC, epochs=120, hidden=256):
    out = np.zeros(len(y), dtype=int)
    prob = np.zeros((len(y), nC), dtype=np.float32)
    for tr, te in folds:
        torch.manual_seed(1000)
        mu, sd = X[tr].mean(0), X[tr].std(0) + 1e-6
        A = torch.tensor((X[tr] - mu) / sd, dtype=torch.float32)
        B = torch.tensor((X[te] - mu) / sd, dtype=torch.float32)
        yt = torch.tensor(y[tr])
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
        with torch.no_grad():
            p = torch.softmax(m(B), 1).numpy()
        prob[te] = p
        out[te] = p.argmax(1)
    return out, prob


def main() -> None:
    classes, y, fold_of = load_esc(ESC / "meta" / "esc50.csv")
    folds = official_folds(fold_of)
    nC = len(classes)
    PF = np.load(ROOT / "runs" / "feat_perframe.npy")
    ENV = np.load(ROOT / "runs" / "feat_frame_env12.npy")

    # 前 2.5 秒 = 帧 0..19，后 2.5 秒 = 帧 20..39
    XA = build_features(PF, ENV, 0, 20)
    XC = build_features(PF, ENV, 20, 40)
    XB = build_features(PF, ENV, 0, 40)

    predA, probA = train_predict(XA, y, folds, nC)
    predC, probC = train_predict(XC, y, folds, nC)
    predB, probB = train_predict(XB, y, folds, nC)

    accA = float(np.mean(predA == y))
    accC = float(np.mean(predC == y))
    accB = float(np.mean(predB == y))
    print(f"A 前 2.5 秒: {accA:.3f}   C 后 2.5 秒: {accC:.3f}   B 完整 5 秒: {accB:.3f}")

    agree = predA == predC
    print(f"\nA 与 C 一致率 {agree.mean()*100:.1f}%")
    print(f"  一致时 A 的准确率 {np.mean(predA[agree] == y[agree]):.3f}  （{agree.sum()} 条）")
    print(f"  不一致时 A 的准确率 {np.mean(predA[~agree] == y[~agree]):.3f}")
    print(f"  不一致时 C 的准确率 {np.mean(predC[~agree] == y[~agree]):.3f}")
    print(f"  不一致时 B 的准确率 {np.mean(predB[~agree] == y[~agree]):.3f}  ← 全量证据能救回多少")

    # 策略 2：一致用 A，不一致用 B
    final2 = np.where(agree, predA, predB)
    acc2 = float(np.mean(final2 == y))
    # 策略 3：不一致就弃权
    cov = float(agree.mean())
    acc3 = float(np.mean(predA[agree] == y[agree]))
    # 策略 4：一致用 A，不一致用 B，但 B 也置信度低就弃权
    confB = probB.max(1)
    keep = agree | (confB > 0.5)
    final4 = np.where(agree, predA, predB)
    acc4 = float(np.mean(final4[keep] == y[keep]))
    cov4 = float(keep.mean())

    print(f"\n策略 1  只用 A（2.5 秒就出）            准确率 {accA:.3f}  覆盖 100%")
    print(f"策略 2  A 与 C 一致→用 A，否则用 B        准确率 {acc2:.3f}  覆盖 100%")
    print(f"策略 3  只在 A、C 一致时作答              准确率 {acc3:.3f}  覆盖 {cov*100:.0f}%")
    print(f"策略 4  不一致时看 B 的置信度(>0.5)       准确率 {acc4:.3f}  覆盖 {cov4*100:.0f}%")

    out = {"acc_A_first_half": round(accA, 4), "acc_C_second_half": round(accC, 4),
           "acc_B_full": round(accB, 4), "agree_rate": round(float(agree.mean()), 4),
           "acc_when_agree": round(float(np.mean(predA[agree] == y[agree])), 4),
           "accA_when_disagree": round(float(np.mean(predA[~agree] == y[~agree])), 4),
           "accB_when_disagree": round(float(np.mean(predB[~agree] == y[~agree])), 4),
           "policy1_A_only": round(accA, 4),
           "policy2_agree_A_else_B": round(acc2, 4),
           "policy3_abstain": {"acc": round(acc3, 4), "coverage": round(cov, 4)},
           "policy4_conf_gate": {"acc": round(acc4, 4), "coverage": round(cov4, 4)}}
    (ROOT / "runs" / "verify_second_half.json").write_text(
        json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print("\n→ runs/verify_second_half.json")


if __name__ == "__main__":
    main()
