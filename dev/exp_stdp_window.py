"""按你的生物学模型实现：权重 = 基础权重 + 权重变化量（Δw），STDP 用 ~10ms 时间窗。

结构对应：
  输入端  → 权重 w = w_base + Δw（Δw 由 STDP 记录）
  神经元本体 → 膜电位 V
  输出端  → 只有发放（脉冲），电流由输出端流向下一层的输入端

STDP 规则（10 ms 窗 ≈ 2.4 步；本实现 5 秒 / 40 帧 / 每帧 30 步 → 1 步 ≈ 4.17 ms）：
  pre 先发放、post 后发放（窗口内）→ Δw += A+   （先收信号后放电：电流变大）
  post 先发放、pre 后发放（窗口内）→ Δw -= A−   （先放电后收信号：电流变小）

关键前提（上一轮的发现）：
  1) pre 活跃信号必须用「上一步是否发放」，不能用 V>2（已复位，恒为 0）
  2) syn 的量级必须和 drive 可比，否则 Δw 再大也没用

配置：扫 drive/syn 增益 + STDP 强度，看准确率与发放率。

用法：python dev/exp_stdp_window.py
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
from exp_fast_stdp import FastSTDPNet, load_wav, ridge_acc, NF, FIELD  # noqa: E402

ESC = ROOT.parent / "audio-cnn" / "data" / "ESC-50-master"
STDP_TAU = 2.4          # 步：10 ms / 4.17 ms ≈ 2.4


def run(net, wav, drive_g, syn_g, a_plus=0.0, a_minus=0.0, tau=STDP_TAU):
    env = net.band_energy(wav)
    dw = np.zeros_like(net.w_base)          # 权重变化量，每样本重置
    V = np.zeros(net.n)
    pd = np.zeros(net.n)
    prev = np.zeros(net.n, dtype=bool)
    tp = np.zeros(net.n, np.float32)         # pre trace
    tq = np.zeros(net.n, np.float32)         # post trace
    decay = float(np.exp(-1.0 / tau))
    c = np.zeros(net.n, int)
    syn_abs = 0.0
    for t in range(net.nf):
        drive = env[t][net.ch]
        for _ in range(30):
            V0 = V.copy()
            act = prev[net.pre].astype(np.float32)          # ← 用上一步发放
            w_eff = np.clip(net.w_base + dw, 0.05, 3.0)
            syn = np.bincount(net.post, weights=w_eff * act * net.sg, minlength=net.n)
            syn_abs += float(np.abs(syn).mean())
            fld = FIELD * np.bincount(net.f_to, weights=pd[net.f_from] * net.f_decay,
                                      minlength=net.n) if len(net.f_to) else np.zeros(net.n)
            V += (1.0 / net.tau_m) * (drive * drive_g + syn * syn_g + fld - V) - 0.01
            spk = V > 2.0
            V[spk] = 0.0
            pd[:] = np.abs(V - V0)
            c += spk.astype(int)
            sf = spk.astype(np.float32)
            if a_plus > 0 or a_minus > 0:
                # pre 先到（trace 高）→ post 发放：Δw 增
                dw += a_plus * sf[net.post] * tp[net.pre]
                # post 先发放（trace 高）→ pre 到：Δw 减
                dw -= a_minus * sf[net.pre] * tq[net.post]
                np.clip(dw, -1.5, 1.5, out=dw)
            tp = decay * tp + sf
            tq = decay * tq + sf
            prev = spk
    steps = net.nf * 30
    return c, float(np.abs(dw).mean()), syn_abs / steps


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

    cfgs = [
        ("orig 5/0.05 no-stdp", 5.0, 0.05, 0.0, 0.0),
        ("2/0.5 no-stdp", 2.0, 0.5, 0.0, 0.0),
        ("2/0.5 stdp 0.05/0.05", 2.0, 0.5, 0.05, 0.05),
        ("2/0.5 stdp 0.2/0.05", 2.0, 0.5, 0.2, 0.05),
        ("2/1.0 no-stdp", 2.0, 1.0, 0.0, 0.0),
        ("2/1.0 stdp 0.2/0.05", 2.0, 1.0, 0.2, 0.05),
    ]
    out = {}
    for name, dg, sg, ap, am in cfgs:
        t0 = time.time()
        F, dws, syns = [], [], []
        for w_ in W:
            c, dwm, synm = run(net, w_, dg, sg, ap, am)
            F.append(c)
            dws.append(dwm)
            syns.append(synm)
        F = np.array(F, dtype=np.float32)
        X = np.hstack([F, T])
        acc, std = ridge_acc(X, y, folds)
        fired = float((F > 0).mean())
        out[name] = {"acc": round(acc, 4), "std": round(std, 4),
                     "fired": round(fired, 4),
                     "mean_dw": round(float(np.mean(dws)), 4),
                     "mean_syn": round(float(np.mean(syns)), 4),
                     "secs": round(time.time() - t0, 0)}
        o = out[name]
        print(f"{name:24s} 准确率 {acc:.3f} ± {std:.3f}  发放 {fired*100:5.1f}%  "
              f"|Δw| {o['mean_dw']:.4f}  |syn| {o['mean_syn']:.4f}  ({o['secs']:.0f}s)")

    (ROOT / "runs" / "stdp_window.json").write_text(
        json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print("\n→ runs/stdp_window.json")


if __name__ == "__main__":
    main()
