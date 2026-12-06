"""为什么「加更多混合数据」收益很小：混合特征本身没有进入新的区域。

分析对象（8 频带默认配置的缓存特征）：
  Fc      2000 条干净片段的 330 维发放计数
  Xtr_m / Xte_m  训练折/测试折构造的混合片段（等 RMS 相加）
  tri / tei      每个混合片段对应的两个父片段索引

量化：
  1. 混合特征与它两个父片段的余弦相似度
  2. 混合特征更接近「max(A,B)」「(A+B)/√2」还是「mean(A,B)」
  3. 在 2000 条干净特征里，混合片段最近邻是不是它的父片段
  4. 混合样本与干净样本在特征空间里的「新增覆盖率」

用法：python dev/analyze_mixture_info.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent


def norm(X):
    return X / (np.linalg.norm(X, axis=1, keepdims=True) + 1e-9)


def main() -> None:
    N = 330
    Fc = np.load(ROOT / "runs" / "feat_nch8.npz")["F"][:, :N]
    d = np.load(ROOT / "runs" / "feat_mix_nch8.npz")
    Xm = d["Xte"][:, :N]
    idx = d["tei"]
    A, B = Fc[idx[:, 0]], Fc[idx[:, 1]]
    M = Xm

    Zn = norm(M)
    cA = (Zn * norm(A)).sum(1)
    cB = (Zn * norm(B)).sum(1)
    cMax = (Zn * norm(np.maximum(A, B))).sum(1)
    cSum = (Zn * norm(A + B)).sum(1)
    cMean = (Zn * norm(A + B, )).sum(1)
    print(f"混合片段数 {len(M)}")
    print(f"与父片段 A 的余弦: {cA.mean():.3f}")
    print(f"与父片段 B 的余弦: {cB.mean():.3f}")
    print(f"与 max(A,B)   的余弦: {cMax.mean():.3f}   ← 越大说明混合≈取较大者")
    print(f"与 (A+B)      的余弦: {cSum.mean():.3f}   ← 越大说明混合≈相加")

    # 最近邻：在 2000 条干净特征里找
    Zc = norm(Fc)
    sims = Zn @ Zc.T                        # (n_mix, 2000)
    nn = sims.argmax(1)
    is_parent = (nn == idx[:, 0]) | (nn == idx[:, 1])
    print(f"\n最近邻是父片段的占比: {is_parent.mean()*100:.1f}%")
    print(f"最近邻相似度中位: {sims.max(1).mean():.3f}")

    # 对照：干净片段自己的最近邻（排除自身）在同类里的占比
    top2 = np.argsort(-Zc @ Zc.T, axis=1)[:, 1]
    # 需要标签
    import csv
    ESC = ROOT.parent / "audio-cnn" / "data" / "ESC-50-master"
    rows = list(csv.DictReader(open(ESC / "meta" / "esc50.csv", encoding="utf-8")))
    classes = sorted({r["category"] for r in rows})
    ci = {c: i for i, c in enumerate(classes)}
    by = {}
    for r in rows:
        by.setdefault(r["category"], []).append(r)
    y = np.array([ci[c] for c in classes for _ in by[c]])
    print(f"干净片段最近邻（排除自身）同类的占比: {(y[top2]==y).mean()*100:.1f}%")

    # 新增覆盖率：混合特征到它两个父片段的平均相似度 vs 到其他干净片段的最高相似度
    other = np.where((np.arange(2000)[None, :] == idx[:, 0:1]) |
                     (np.arange(2000)[None, :] == idx[:, 1:2]), -1, sims).max(1)
    print(f"\n混合→父片段 最大相似度 {np.maximum(cA, cB).mean():.3f}")
    print(f"混合→非父片段 最大相似度 {other.mean():.3f}")
    print("（如果两者接近，说明混合特征落在已有的干净特征密集区，没有带来新区域）")

    out = {"n_mix": int(len(M)), "cos_parentA": round(float(cA.mean()), 4),
           "cos_parentB": round(float(cB.mean()), 4),
           "cos_max": round(float(cMax.mean()), 4), "cos_sum": round(float(cSum.mean()), 4),
           "nn_is_parent_pct": round(float(is_parent.mean() * 100), 1),
           "nn_sim": round(float(sims.max(1).mean()), 4),
           "clean_nn_same_class_pct": round(float((y[top2] == y).mean() * 100), 1),
           "cos_parent_max": round(float(np.maximum(cA, cB).mean()), 4),
           "cos_nonparent_max": round(float(other.mean()), 4)}
    (ROOT / "runs" / "mixture_info_analysis.json").write_text(
        json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print("\n→ runs/mixture_info_analysis.json")


if __name__ == "__main__":
    main()
