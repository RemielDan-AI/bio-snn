"""一个神经元管一个类：稀疏连接 + 阈值激活，激活越多越像。

你的设想：
  每个类一个神经元，它自己挑「连哪些输入」（最佳连接位置/权重），
  只读这个神经元的激活次数，激活最多 = 最像。

实现（无反向传播，纯统计自组织）：
  1. 训练折上算每类的均值 μ_c（z-score 空间）
  2. 类神经元 c 只连「μ_c 比全局均值高的前 k 个维度」，权重 = max(0, μ_c − μ_全局)
  3. 激活 = Σ_i w_ci · max(0, x_i − θ)   （阈值 θ 模拟「超过才发一次」）
  4. 预测 = argmax_c 激活

扫 k ∈ {20, 50, 100, 330} × θ ∈ {0, 0.5, 1.0}，官方 5 折。
对照：线性 ridge ≈ 0.42、MLP ≈ 0.50。

用法：python dev/exp_class_neuron.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "dev"))
from official_eval import load_esc, official_folds  # noqa: E402
from run_eval import load_temporal  # noqa: E402
from exp_fast_stdp import NF  # noqa: E402
from exp_fullband import load_wav_sr  # noqa: E402

ESC = ROOT.parent / "audio-cnn" / "data" / "ESC-50-master"
KS = (20, 50, 100, 330)
THETAS = (0.0, 0.5, 1.0)


def main() -> None:
    classes, y, fold_of = load_esc(ESC / "meta" / "esc50.csv")
    folds = official_folds(fold_of)
    nC = len(classes)
    import csv
    rows = list(csv.DictReader(open(ESC / "meta" / "esc50.csv", encoding="utf-8")))
    by = {}
    for r in rows:
        by.setdefault(r["category"], []).append(ESC / "audio" / r["filename"])
    paths = [p for c in classes for p in by[c]]
    Fc = np.load(ROOT / "runs" / "feat_nch8.npz")["F"]
    temporal = load_temporal(ESC)["temporal_feats"]
    T = np.array([temporal(load_wav_sr(p, 8000), n_frames=NF) for p in paths], dtype=np.float32)
    X = np.hstack([Fc, T]).astype(np.float32)

    out = {}
    for k in KS:
        for th in THETAS:
            accs = []
            for tr, te in folds:
                mu = X[tr].mean(0)
                sd = X[tr].std(0) + 1e-6
                A = (X[tr] - mu) / sd
                B = (X[te] - mu) / sd
                g = mu  # 全局均值（已被中心化后接近 0，这里用类别对全局的偏离）
                cent = np.array([A[y[tr] == c].mean(0) for c in range(nC)])   # (nC, D)
                W = np.zeros_like(cent)
                for c in range(nC):
                    dev = cent[c] - cent.mean(0)          # 该类相对其他类的偏离
                    idx = np.argsort(-dev)[:k]            # 只连最正的 k 个维度
                    w = np.maximum(dev[idx], 0)
                    W[c, idx] = w / (w.sum() + 1e-9)
                # 阈值激活
                act = np.maximum(B - th, 0) @ W.T   # (nTest, nC)
                pred = act.argmax(1)
                accs.append(float(np.mean(pred == y[te])))
            out[f"k{k}_th{th}"] = round(float(np.mean(accs)), 4)
            print(f"k={k:3d} 阈值 θ={th:.1f}   准确率 {np.mean(accs):.3f} ± {np.std(accs):.3f}")

    best = max(out.items(), key=lambda kv: kv[1])
    print(f"\n最佳：{best[0]} = {best[1]:.3f}   （对照：ridge 0.42 / MLP 0.50）")
    (ROOT / "runs" / "class_neuron.json").write_text(
        json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print("→ runs/class_neuron.json")


if __name__ == "__main__":
    main()
