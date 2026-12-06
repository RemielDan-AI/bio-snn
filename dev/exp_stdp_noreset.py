"""完全不恢复（decay=1.0）+ 不裁剪 Δw：会出现「波动」还是「阈值锁死」？

你的两个预测：
  A. 波动：Δw 同向累积过度 → STDP 性质反转（过度抑制→反向补强、过度补强→反向抑制）
  B. 锁死：到达某个阈值后 STDP 修正失效，再也补不回来

做法：N=330，drive=2.0 syn=1.0 A+=0.4 A−=0.2，decay=1.0（不恢复），
Δw 不裁剪，只把有效权重限制在 [0.0, 5.0]（保证 E/I 符号有意义）。
连续跑 4000 条（≈2 个 epoch，顺序打乱两遍），每 200 条一块，记录：
  准确率、mean|Δw|、带符号 mean Δw、正向突触占比、被钉在下界/上界的突触占比
看：均值是否振荡（符号交替）、是否有大量突触被钉死（不可恢复）。

用法：python dev/exp_stdp_noreset.py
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
TAU, DECAY, BLOCK = 2.4, 1.0, 200
EPOCHS = 2
W_LO, W_HI = 0.0, 5.0


def run_one(net, wav, dw):
    env = net.band_energy(wav)
    V = np.zeros(net.n)
    pd = np.zeros(net.n)
    prev = np.zeros(net.n, dtype=bool)
    tp = np.zeros(net.n, np.float32)
    tq = np.zeros(net.n, np.float32)
    d = float(np.exp(-1.0 / TAU))
    c = np.zeros(net.n, int)
    for t in range(net.nf):
        drive = env[t][net.ch]
        for _ in range(30):
            V0 = V.copy()
            act = prev[net.pre].astype(np.float32)
            w_eff = np.clip(net.w_base + dw, W_LO, W_HI)
            syn = np.bincount(net.post, weights=w_eff * act * net.sg, minlength=net.n)
            fld = FIELD * np.bincount(net.f_to, weights=pd[net.f_from] * net.f_decay,
                                      minlength=net.n) if len(net.f_to) else np.zeros(net.n)
            V += (1.0 / net.tau_m) * (drive * DRIVE_G + syn * SYN_G + fld - V) - 0.01
            spk = V > 2.0
            V[spk] = 0.0
            pd[:] = np.abs(V - V0)
            c += spk.astype(int)
            sf = spk.astype(np.float32)
            dw += A_PLUS * sf[net.post] * tp[net.pre]
            dw -= A_MINUS * sf[net.pre] * tq[net.post]
            tp = d * tp + sf
            tq = d * tq + sf
            prev = spk
    return c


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

    # clean 参照
    dw = np.zeros_like(net.w_base)
    Fc = []
    for w_ in W:
        dw[:] = 0.0
        Fc.append(run_one(net, w_, dw))
    Xc = np.hstack([np.array(Fc, dtype=np.float32), T])

    def cv_pred(Xtr, Xte, tr, te):
        mu, sd = Xtr[tr].mean(0), Xtr[tr].std(0) + 1e-6
        Ytr = np.eye(len(classes))[y[tr]]
        A = (Xtr[tr] - mu) / sd
        Wc = np.linalg.solve(A.T @ A + 10.0 * np.eye(A.shape[1]), A.T @ Ytr)
        return ((Xte[te] - mu) / sd @ Wc).argmax(1)

    acc_c = float(np.mean([np.mean(cv_pred(Xc, Xc, tr, te) == y[te]) for tr, te in folds]))
    print(f"clean 五折 {acc_c:.3f}")

    # 连续跑 EPOCHS 遍
    order = np.random.default_rng(7).permutation(len(y))
    dw = np.zeros_like(net.w_base)
    Fs, stats = [], []
    t0 = time.time()
    for ep in range(EPOCHS):
        for i in order:
            c = run_one(net, W[i], dw)
            Fs.append(c)
            stats.append({"abs": float(np.abs(dw).mean()), "signed": float(dw.mean()),
                          "pos_frac": float((dw > 0).mean()),
                          "lo": float(((net.w_base + dw) <= W_LO + 1e-6).mean()),
                          "hi": float(((net.w_base + dw) >= W_HI - 1e-6).mean())})
        print(f"  epoch {ep+1} 完成 ({time.time()-t0:.0f}s)  |Δw| {np.mean(stats[-1]['abs']):.3f}")

    X = np.hstack([np.array(Fs, dtype=np.float32), np.tile(T, (EPOCHS, 1))])
    pred = np.zeros(len(X), dtype=int)
    for tr, te in folds:
        idxs = np.arange(len(X))
        pred[te] = cv_pred(Xc, X, tr, te)
    yy = np.concatenate([y[order] for _ in range(EPOCHS)])
    ok = (pred == yy).astype(float)

    blocks = []
    for i in range(0, len(ok), BLOCK):
        s = stats[i:i + BLOCK]
        blocks.append({"acc": round(float(ok[i:i + BLOCK].mean()), 3),
                       "abs": round(float(np.mean([z["abs"] for z in s])), 3),
                       "signed": round(float(np.mean([z["signed"] for z in s])), 3),
                       "pos": round(float(np.mean([z["pos_frac"] for z in s])), 3),
                       "lo": round(float(np.mean([z["lo"] for z in s])), 3),
                       "hi": round(float(np.mean([z["hi"] for z in s])), 3)})
    print(f"\n{'块':>3s} {'准确率':>7s} {'|Δw|':>7s} {'meanΔw':>7s} {'正向占比':>7s} {'下界':>6s} {'上界':>6s}")
    for i, b in enumerate(blocks):
        print(f"{i:3d} {b['acc']:7.3f} {b['abs']:7.3f} {b['signed']:+7.3f} {b['pos']:7.3f} "
              f"{b['lo']:6.3f} {b['hi']:6.3f}")
    signs = [1 if b["signed"] > 0 else -1 for b in blocks]
    flips = sum(1 for a, b in zip(signs, signs[1:]) if a != b)
    print(f"\n带符号 meanΔw 的符号翻转次数：{flips}（波动假说会 >3）")
    print(f"末块下界/上界占比：{blocks[-1]['lo']:.3f} / {blocks[-1]['hi']:.3f}（锁死假说会显著升高）")

    (ROOT / "runs" / "stdp_noreset.json").write_text(json.dumps({
        "clean_acc": round(acc_c, 4), "blocks": blocks, "sign_flips": flips,
    }, ensure_ascii=False, indent=2), encoding="utf-8")
    print("\n→ runs/stdp_noreset.json")


if __name__ == "__main__":
    main()
