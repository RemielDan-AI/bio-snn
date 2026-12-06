"""疲劳是否随冗余（神经元数）减少、以及是否「饱和」而非单调下降。

假设：
  恢复只要在「其他神经元都疲劳之前」完成，就不会继续下降 → 应该看到**饱和**而不是单调跌。

做法：N ∈ {330, 620, 1200}（L=(N/1200)^(1/3) 保持密度），decay=0.95 连续跑 2000 条：
  clean  每样本清零 → 5 折准确率（参照）
  cont   Δw 跨样本保留 + 每样本衰减 0.95
  按 200 条分块（10 块）看曲线；同时记录 |Δw| 的分块均值（是否饱和）

用法：python dev/exp_fatigue_scaling.py
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "dev"))
from run_eval import load_temporal  # noqa: E402
from exp_fast_stdp import FastSTDPNet, load_wav, NF  # noqa: E402
from exp_stdp_fatigue import run_sample  # noqa: E402

ESC = ROOT.parent / "audio-cnn" / "data" / "ESC-50-master"
NS = (330, 620, 1200)
DECAY = 0.95
BLOCK = 200


def main() -> None:
    import csv
    rows = list(csv.DictReader(open(ESC / "meta" / "esc50.csv", encoding="utf-8")))
    classes = sorted({r["category"] for r in rows})
    ci = {c: i for i, c in enumerate(classes)}
    by = {}
    for r in rows:
        by.setdefault(r["category"], []).append(ESC / "audio" / r["filename"])
    W, y = [], []
    for c in classes:
        for p in by[c]:
            W.append(load_wav(p))
            y.append(ci[c])
    y = np.array(y)
    perm = np.random.default_rng(123).permutation(len(y))
    W = [W[i] for i in perm]
    y = y[perm]
    idx = np.random.default_rng(42).permutation(len(y))
    parts = np.array_split(idx, 5)
    folds = [(np.concatenate([parts[j] for j in range(5) if j != f]), parts[f]) for f in range(5)]
    temporal = load_temporal(ESC)["temporal_feats"]
    T = np.array([temporal(w, n_frames=NF) for w in W], dtype=np.float32)

    out = {}
    for N in NS:
        L = (N / 1200.0) ** (1 / 3)
        net = FastSTDPNet(n=N, L=L, a_plus=0.0)
        t0 = time.time()
        # clean
        dw = np.zeros_like(net.w_base)
        Fc = []
        for w_ in W:
            dw[:] = 0.0
            c, _ = run_sample(net, w_, dw, decay=0.0)
            Fc.append(c)
        Xc = np.hstack([np.array(Fc, dtype=np.float32), T])

        def cv_pred(Xtr, Xte, tr, te):
            mu, sd = Xtr[tr].mean(0), Xtr[tr].std(0) + 1e-6
            Ytr = np.eye(len(classes))[y[tr]]
            A = (Xtr[tr] - mu) / sd
            Wc = np.linalg.solve(A.T @ A + 10.0 * np.eye(A.shape[1]), A.T @ Ytr)
            return ((Xte[te] - mu) / sd @ Wc).argmax(1)

        pred_c = np.zeros(len(y), dtype=int)
        for tr, te in folds:
            pred_c[te] = cv_pred(Xc, Xc, tr, te)
        acc_c = float(np.mean(pred_c == y))

        # cont (decay)
        dw = np.zeros_like(net.w_base)
        Fc2, dws = [], []
        for w_ in W:
            c, dwm = run_sample(net, w_, dw, decay=DECAY)
            Fc2.append(c)
            dws.append(dwm)
        X2 = np.hstack([np.array(Fc2, dtype=np.float32), T])
        pred = np.zeros(len(y), dtype=int)
        for tr, te in folds:
            pred[te] = cv_pred(Xc, X2, tr, te)
        ok = (pred == y).astype(float)
        blocks = [float(ok[i:i + BLOCK].mean()) for i in range(0, len(ok), BLOCK)]
        dwb = [float(np.mean(dws[i:i + BLOCK])) for i in range(0, len(dws), BLOCK)]
        out[N] = {"L": round(L, 3), "clean_acc": round(acc_c, 4),
                  "cont_acc": round(float(ok.mean()), 4),
                  "blocks": [round(b, 3) for b in blocks],
                  "block_dw": [round(b, 3) for b in dwb],
                  "drift": round(blocks[-1] - blocks[0], 3),
                  "first3": round(float(np.mean(blocks[:3])), 3),
                  "last3": round(float(np.mean(blocks[-3:])), 3),
                  "secs": round(time.time() - t0, 0)}
        o = out[N]
        print(f"N={N:5d}  clean {o['clean_acc']:.3f}  cont {o['cont_acc']:.3f}  "
              f"首3块 {o['first3']:.3f} → 末3块 {o['last3']:.3f} (Δ{o['drift']:+.3f})")
        print(f"        分块: {o['blocks']}")
        print(f"        |Δw|: {o['block_dw']}   ({o['secs']:.0f}s)")

    (ROOT / "runs" / "fatigue_scaling.json").write_text(
        json.dumps({str(k): v for k, v in out.items()}, ensure_ascii=False, indent=2),
        encoding="utf-8")
    print("\n→ runs/fatigue_scaling.json")


if __name__ == "__main__":
    main()
