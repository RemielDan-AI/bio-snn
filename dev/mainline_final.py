"""主线收口：把今天验证过的所有改进合成一个配置，给出最终数字。

配置（全部来自已验证结论）：
  N = 330（L=0.65，密度不变）
  drive 2.0 / syn 1.0（让突触真正参与）
  样本内 STDP：A+=0.4、A−=0.2（比例 0.5）、窗 2.4 步（10 ms）、Δw 每样本重置
  读出：全维 ridge，λ=10，类别均衡加权
  评估：ESC-50 50 类 5 折

两组对比：
  A  ESC only                     （2000 条）
  B  ESC + 真实录音窗（~1440 条）  （5 类真实录音，5 秒窗）

用法：python dev/mainline_final.py
"""
from __future__ import annotations

import json
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "dev"))
from run_eval import load_temporal  # noqa: E402
from exp_fast_stdp import FastSTDPNet, load_wav, NF  # noqa: E402
from exp_stdp_window import run as run_stdp  # noqa: E402

ESC = ROOT.parent / "audio-cnn" / "data" / "ESC-50-master"
REAL = ROOT / "data" / "data"
SR = 8000
N, L = 330, (330 / 1200.0) ** (1 / 3)
DG, SG, AP, AM = 2.0, 1.0, 0.4, 0.2
FILE2CLASS = {"rain": "rain", "wave": "sea_waves", "birds": "chirping_birds",
              "crackle": "crackling_fire", "clock_fast": "clock_tick",
              "clock_slow": "clock_tick"}


def main() -> None:
    import csv
    rows = list(csv.DictReader(open(ESC / "meta" / "esc50.csv", encoding="utf-8")))
    classes = sorted({r["category"] for r in rows})
    ci = {c: i for i, c in enumerate(classes)}
    by = defaultdict(list)
    for r in rows:
        by[r["category"]].append(ESC / "audio" / r["filename"])
    W, y = [], []
    for c in classes:
        for p in by[c]:
            W.append(load_wav(p))
            y.append(ci[c])
    y = np.array(y)
    net = FastSTDPNet(n=N, L=L, a_plus=AP)
    temporal = load_temporal(ESC)["temporal_feats"]
    T = np.array([temporal(w, n_frames=NF) for w in W], dtype=np.float32)

    t0 = time.time()
    F = np.array([run_stdp(net, w, DG, SG, AP, AM)[0] for w in W], dtype=np.float32)
    X_esc = np.hstack([F, T])
    print(f"ESC 特征 {X_esc.shape} ({time.time()-t0:.0f}s)")

    Xr, yr = [], []
    for f in sorted(REAL.glob("*.wav")):
        cls = FILE2CLASS.get(f.stem)
        if cls not in ci:
            continue
        w = load_wav(f)
        for s in range(0, len(w) - 5 * SR + 1, 5 * SR):
            seg = w[s:s + 5 * SR]
            c = run_stdp(net, seg, DG, SG, AP, AM)[0]
            Xr.append(np.concatenate([c, temporal(seg, n_frames=NF)]))
            yr.append(ci[cls])
    X_real, y_real = np.array(Xr, dtype=np.float32), np.array(yr)
    print(f"真实录音窗 {X_real.shape} ({time.time()-t0:.0f}s)")

    idx = np.random.default_rng(42).permutation(len(y))
    parts = np.array_split(idx, 5)
    folds = [(np.concatenate([parts[j] for j in range(5) if j != f]), parts[f]) for f in range(5)]

    def evaluate(X, yv, extra=None):
        accs = []
        for tr, te in folds:
            Xtr, ytr = X[tr], yv[tr]
            if extra is not None:
                Xtr = np.vstack([Xtr, extra[0]])
                ytr = np.concatenate([ytr, extra[1]])
            mu, sd = Xtr.mean(0), Xtr.std(0) + 1e-6
            A = (Xtr - mu) / sd
            Ytr = np.eye(len(classes))[ytr]
            cnt = np.bincount(ytr, minlength=len(classes)).astype(float)
            wt = 1.0 / np.maximum(cnt[ytr], 1)
            A2 = A * np.sqrt(wt)[:, None]
            Yw = Ytr * np.sqrt(wt)[:, None]
            Wc = np.linalg.solve(A2.T @ A2 + 10.0 * np.eye(A.shape[1]), A2.T @ Yw)
            pr = ((X[te] - mu) / sd @ Wc).argmax(1)
            accs.append(float(np.mean(pr == yv[te])))
        return float(np.mean(accs)), float(np.std(accs))

    a_esc, s_esc = evaluate(X_esc, y)
    a_mix, s_mix = evaluate(X_esc, y, extra=(X_real, y_real))
    print(f"\nA  ESC only            {a_esc:.3f} ± {s_esc:.3f}")
    print(f"B  ESC + 真实录音窗     {a_mix:.3f} ± {s_mix:.3f}")

    (ROOT / "runs" / "mainline_final.json").write_text(json.dumps({
        "config": {"N": N, "L": round(L, 3), "drive": DG, "syn": SG,
                   "A_plus": AP, "A_minus": AM, "stdp_tau_steps": 2.4,
                   "readout": "ridge lambda=10, class-balanced"},
        "esc_only": {"acc": round(a_esc, 4), "std": round(s_esc, 4)},
        "esc_plus_real": {"acc": round(a_mix, 4), "std": round(s_mix, 4)},
    }, ensure_ascii=False, indent=2), encoding="utf-8")
    print("\n→ runs/mainline_final.json")


if __name__ == "__main__":
    main()
