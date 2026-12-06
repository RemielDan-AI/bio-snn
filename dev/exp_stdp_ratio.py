"""扫 A−/A+ 比例：STDP 的「削弱」相对「加强」应该多大？

固定 drive=2.0、syn=1.0、A+=0.4、τ=2.4 步（10 ms），扫比例 r = A−/A+：
  r = 0      只加强（无抑制）
  r = 1/8    轻微抑制
  r = 1/4    之前用的
  r = 1/2
  r = 1      对称
  r = 2      抑制主导（经典 STDP 常是 A− 略大）

用法：python dev/exp_stdp_ratio.py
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
from exp_fast_stdp import FastSTDPNet, load_wav, ridge_acc, NF  # noqa: E402
from exp_stdp_window import run  # noqa: E402

ESC = ROOT.parent / "audio-cnn" / "data" / "ESC-50-master"
DRIVE_G, SYN_G, A_PLUS = 2.0, 1.0, 0.4
RATIOS = (0.0, 0.125, 0.25, 0.5, 1.0, 2.0)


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
    idx = np.random.default_rng(42).permutation(len(y))
    parts = np.array_split(idx, 5)
    folds = [(np.concatenate([parts[j] for j in range(5) if j != f]), parts[f]) for f in range(5)]
    temporal = load_temporal(ESC)["temporal_feats"]
    T = np.array([temporal(w, n_frames=NF) for w in W], dtype=np.float32)
    net = FastSTDPNet(a_plus=0.0)

    out = {}
    print(f"drive={DRIVE_G} syn={SYN_G} A+={A_PLUS}")
    for r in RATIOS:
        t0 = time.time()
        F, dws = [], []
        for w_ in W:
            c, dwm, _ = run(net, w_, DRIVE_G, SYN_G, A_PLUS, A_PLUS * r)
            F.append(c)
            dws.append(dwm)
        F = np.array(F, dtype=np.float32)
        X = np.hstack([F, T])
        acc, std = ridge_acc(X, y, folds)
        out[r] = {"ratio": r, "acc": round(acc, 4), "std": round(std, 4),
                  "mean_dw": round(float(np.mean(dws)), 4),
                  "fired": round(float((F > 0).mean()), 4),
                  "secs": round(time.time() - t0, 0)}
        o = out[r]
        print(f"  A−/A+ = {r:5.3f}  准确率 {acc:.3f} ± {std:.3f}  |Δw| {o['mean_dw']:.4f}  "
              f"发放 {o['fired']*100:5.1f}%  ({o['secs']:.0f}s)")

    best = max(out.values(), key=lambda o: o["acc"])
    print(f"\n最佳比例 {best['ratio']} → {best['acc']:.3f}")
    (ROOT / "runs" / "stdp_ratio.json").write_text(
        json.dumps({str(k): v for k, v in out.items()}, ensure_ascii=False, indent=2),
        encoding="utf-8")
    print("→ runs/stdp_ratio.json")


if __name__ == "__main__":
    main()
