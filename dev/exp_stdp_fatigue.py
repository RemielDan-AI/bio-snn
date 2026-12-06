"""STDP 的「长程恢复 / 疲劳」问题：不立刻归零，会不会干扰后续任务？

你提出的机制：
  1) STDP 的调整不应立即归零，而是**慢慢恢复**（静息时调回原权重）；
  2) 若恢复不完，就会干扰下一个任务 —— 类比「工作时间长了会出错」；
  3) 冗余神经元的作用是**吸收这些调整**，但冗余有限，所以长时间工作会退化。

实验设计：
  clean  每个样本前把 Δw 清零（当前做法）→ 训练一个 ridge（5 折）
  cont   按固定顺序连续跑，Δw 跨样本保留 + 每样本衰减 λ：
           λ=0.95（慢恢复，模拟「不休息」）
           λ=0.70（快恢复，模拟「有静息恢复」）
         用 clean 训练好的 ridge 给 cont 的特征打分，按时间分块统计准确率，
         看准确率是否随「工作时间」下降、以及恢复速度是否能缓解。

指标：总体准确率、时间分块（每 200 条）准确率、|Δw| 随时间的变化。

用法：python dev/exp_stdp_fatigue.py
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
from exp_fast_stdp import FastSTDPNet, load_wav, NF, FIELD  # noqa: E402

ESC = ROOT.parent / "audio-cnn" / "data" / "ESC-50-master"
DRIVE_G, SYN_G, A_PLUS, A_MINUS = 2.0, 1.0, 0.4, 0.2
STDP_TAU = 2.4
BLOCK = 200


def run_sample(net, wav, dw, decay, a_plus=A_PLUS, a_minus=A_MINUS, tau=STDP_TAU):
    """跑一个样本；dw 为跨样本保留的权重变化量（会被原地更新并返回）。"""
    env = net.band_energy(wav)
    dw[:] = decay * dw                      # ← 样本间的「恢复」（decay=1 表示完全不恢复）
    V = np.zeros(net.n)
    pd = np.zeros(net.n)
    prev = np.zeros(net.n, dtype=bool)
    tp = np.zeros(net.n, np.float32)
    tq = np.zeros(net.n, np.float32)
    d = float(np.exp(-1.0 / tau))
    c = np.zeros(net.n, int)
    for t in range(net.nf):
        drive = env[t][net.ch]
        for _ in range(30):
            V0 = V.copy()
            act = prev[net.pre].astype(np.float32)
            w_eff = np.clip(net.w_base + dw, 0.05, 3.0)
            syn = np.bincount(net.post, weights=w_eff * act * net.sg, minlength=net.n)
            fld = FIELD * np.bincount(net.f_to, weights=pd[net.f_from] * net.f_decay,
                                      minlength=net.n) if len(net.f_to) else np.zeros(net.n)
            V += (1.0 / net.tau_m) * (drive * DRIVE_G + syn * SYN_G + fld - V) - 0.01
            spk = V > 2.0
            V[spk] = 0.0
            pd[:] = np.abs(V - V0)
            c += spk.astype(int)
            sf = spk.astype(np.float32)
            if a_plus > 0:
                dw += a_plus * sf[net.post] * tp[net.pre]
                dw -= a_minus * sf[net.pre] * tq[net.post]
                np.clip(dw, -1.5, 1.5, out=dw)
            tp = d * tp + sf
            tq = d * tq + sf
            prev = spk
    return c, float(np.abs(dw).mean())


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
    perm0 = np.random.default_rng(123).permutation(len(y))   # 打乱顺序，避免按类分块
    W = [W[i] for i in perm0]; y = y[perm0]
    idx = np.random.default_rng(42).permutation(len(y))
    parts = np.array_split(idx, 5)
    folds = [(np.concatenate([parts[j] for j in range(5) if j != f]), parts[f]) for f in range(5)]
    temporal = load_temporal(ESC)["temporal_feats"]
    T = np.array([temporal(w, n_frames=NF) for w in W], dtype=np.float32)
    net = FastSTDPNet(a_plus=0.0)

    # ---- clean：每样本清零（decay=0）----
    t0 = time.time()
    dw = np.zeros_like(net.w_base)
    F_clean = []
    for w_ in W:
        dw[:] = 0.0
        c, _ = run_sample(net, w_, dw, decay=0.0)
        F_clean.append(c)
    F_clean = np.array(F_clean, dtype=np.float32)
    X_clean = np.hstack([F_clean, T])
    print(f"clean 特征完成 ({time.time()-t0:.0f}s)")

    # 用 clean 训练 ridge（5 折），并得到全量模型用于评估 cont
    def fit_full(X, y):
        mu, sd = X.mean(0), X.std(0) + 1e-6
        A = (X - mu) / sd
        Y = np.eye(len(classes))[y]
        Wc = np.linalg.solve(A.T @ A + 10.0 * np.eye(A.shape[1]), A.T @ Y)
        return mu, sd, Wc

    def cv_pred(Xtr, Xte, tr, te):
        mu, sd = Xtr[tr].mean(0), Xtr[tr].std(0) + 1e-6
        Ytr = np.eye(len(classes))[y[tr]]
        A = (Xtr[tr] - mu) / sd
        Wc = np.linalg.solve(A.T @ A + 10.0 * np.eye(A.shape[1]), A.T @ Ytr)
        return ((Xte[te] - mu) / sd @ Wc).argmax(1)

    pred_clean = np.zeros(len(y), dtype=int)
    for tr, te in folds:
        pred_clean[te] = cv_pred(X_clean, X_clean, tr, te)
    acc_clean = float(np.mean(pred_clean == y))
    ok_c = (pred_clean == y).astype(float)
    blocks_c = [float(ok_c[i:i + BLOCK].mean()) for i in range(0, len(ok_c), BLOCK)]
    print(f"clean 五折准确率 {acc_clean:.3f}  首块 {blocks_c[0]:.3f} → 末块 {blocks_c[-1]:.3f} "
          f"(Δ{blocks_c[-1]-blocks_c[0]:+.3f})   ← 对照组（无跨样本累积）")

    out = {"clean_acc": round(acc_clean, 4),
           "clean_blocks": [round(b, 3) for b in blocks_c],
           "configs": {}}
    for decay in (0.95, 0.70):
        t1 = time.time()
        dw = np.zeros_like(net.w_base)
        Fs, dws = [], []
        for w_ in W:
            c, dwm = run_sample(net, w_, dw, decay=decay)
            Fs.append(c)
            dws.append(dwm)
        X = np.hstack([np.array(Fs, dtype=np.float32), T])
        pred = np.zeros(len(y), dtype=int)
        for tr, te in folds:
            pred[te] = cv_pred(X_clean, X, tr, te)
        ok = (pred == y).astype(float)
        blocks = [float(ok[i:i + BLOCK].mean()) for i in range(0, len(ok), BLOCK)]
        acc = float(ok.mean())
        out["configs"][f"decay{decay}"] = {
            "acc": round(acc, 4),
            "blocks": [round(b, 3) for b in blocks],
            "first_block": round(blocks[0], 3), "last_block": round(blocks[-1], 3),
            "drop": round(blocks[-1] - blocks[0], 3),
            "mean_dw_start": round(float(np.mean(dws[:20])), 4),
            "mean_dw_end": round(float(np.mean(dws[-20:])), 4),
            "secs": round(time.time() - t1, 0),
        }
        o = out["configs"][f"decay{decay}"]
        print(f"decay={decay}: 连续跑准确率 {acc:.3f}  首块 {o['first_block']:.3f} → "
              f"末块 {o['last_block']:.3f} (Δ{o['drop']:+.3f})  "
              f"|Δw| 首 {o['mean_dw_start']:.3f} → 末 {o['mean_dw_end']:.3f}  ({o['secs']:.0f}s)")

    (ROOT / "runs" / "stdp_fatigue.json").write_text(
        json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print("\n→ runs/stdp_fatigue.json")


if __name__ == "__main__":
    main()
