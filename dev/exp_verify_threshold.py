"""放宽验证判据：用「后半段对第一印象的支持度」代替硬性 A==C。

验证分数（都可实时算）：
  s1 = p_C(A 的类)                   后半段给第一印象打的分
  s2 = p_B(A 的类)                   全量给第一印象打的分
  s3 = p_A(A 的类) - 第二名的概率      第一印象的把握

策略：
  verified = s ≥ τ
  verified → 输出 A；否则 → 输出 B（或弃权）

扫 τ，给出「覆盖率 vs 确认后准确率」曲线，并与硬性 A==C（覆盖 0.381 / 准确 0.657）对比。

用法：python dev/exp_verify_threshold.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "dev"))
from official_eval import load_esc, official_folds  # noqa: E402
from exp_verify_second_half import build_features, train_predict  # noqa: E402


def curve(score, predA, predB, y, taus):
    rows = []
    for tau in taus:
        ok = score >= tau
        cov = float(ok.mean())
        if ok.sum() == 0:
            rows.append({"tau": tau, "coverage": 0.0, "acc_verified": 0.0, "acc_policy_B": 0.0})
            continue
        acc_v = float(np.mean(predA[ok] == y[ok]))
        final = np.where(ok, predA, predB)
        acc_p = float(np.mean(final == y))
        rows.append({"tau": round(tau, 2), "coverage": round(cov, 3),
                     "acc_verified": round(acc_v, 3), "acc_policy_B": round(acc_p, 3)})
    return rows


def main() -> None:
    classes, y, fold_of = load_esc(ESC := (ROOT.parent / "audio-cnn" / "data" / "ESC-50-master"), "meta", "esc50.csv") if False else load_esc()
    folds = official_folds(fold_of)
    nC = len(classes)
    PF = np.load(ROOT / "runs" / "feat_perframe.npy")
    ENV = np.load(ROOT / "runs" / "feat_frame_env12.npy")

    XA = build_features(PF, ENV, 0, 20)
    XC = build_features(PF, ENV, 20, 40)
    XB = build_features(PF, ENV, 0, 40)
    pA, qA = train_predict(XA, y, folds, nC)
    pC, qC = train_predict(XC, y, folds, nC)
    pB, qB = train_predict(XB, y, folds, nC)

    print(f"A {np.mean(pA==y):.3f}   C {np.mean(pC==y):.3f}   B {np.mean(pB==y):.3f}")

    # 1) 后半段对 A 的支持度
    s1 = qC[np.arange(len(y)), pA]
    # 2) 全量对 A 的支持度
    s2 = qB[np.arange(len(y)), pA]
    # 3) A 自身的把握（top1 - top2）
    top2 = np.sort(qA, 1)[:, -2:]
    s3 = top2[:, 1] - top2[:, 0]

    out = {}
    for name, s in (("pC[A]", s1), ("pB[A]", s2), ("marginA", s3)):
        rows = curve(s, pA, pB, y, np.arange(0.05, 0.96, 0.05))
        out[name] = rows
        print(f"\n验证分数 = {name}")
        print(f"{'τ':>5s} {'覆盖':>6s} {'确认后准确':>10s} {'确认→A否则B':>12s}")
        for r in rows:
            if r["coverage"] == 0:
                continue
            print(f"{r['tau']:5.2f} {r['coverage']:6.3f} {r['acc_verified']:10.3f} {r['acc_policy_B']:12.3f}")

    # 硬性 A==C 作为基准
    hard = pA == pC
    out["hard_A_eq_C"] = {"coverage": round(float(hard.mean()), 3),
                          "acc_verified": round(float(np.mean(pA[hard] == y[hard])), 3),
                          "acc_policy_B": round(float(np.mean(np.where(hard, pA, pB) == y)), 3)}
    print(f"\n基准（硬性 A==C）：覆盖 {out['hard_A_eq_C']['coverage']:.3f}  "
          f"确认后 {out['hard_A_eq_C']['acc_verified']:.3f}  "
          f"策略B {out['hard_A_eq_C']['acc_policy_B']:.3f}")

    (ROOT / "runs" / "verify_threshold.json").write_text(
        json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print("\n→ runs/verify_threshold.json")


if __name__ == "__main__":
    main()
