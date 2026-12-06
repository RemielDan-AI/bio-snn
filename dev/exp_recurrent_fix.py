"""发现：原网络的突触通路是死的（act ≡ 0）——修复后 STDP 才能真正生效。

原因：`act = (V[self.pre] > 2.0)`，但同一时间步里 `V[spk] = 0.0`（发放后立即复位），
所以下一步开始时 V 永远不可能 >2 → act 恒为 0 → syn 恒为 0 →
**突触权重 w（以及 STDP 对 w 的任何修改）对动力学完全没有作用。**

本实验对比：
  dead    原样（act 恒 0，仅电场在起作用）
  fix     用「上一步是否发放」作为 pre 活跃信号（真正的脉冲传递）
  fix+A   修复 + 样本内 fast STDP（A=0.02 / 0.2）

指标：准确率、平均 |syn|、平均 act、平均发放率。

用法：python dev/exp_recurrent_fix.py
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
from exp_fast_stdp import FastSTDPNet, load_wav, ridge_acc, N, L, NF, FIELD  # noqa: E402

ESC = ROOT.parent / "audio-cnn" / "data" / "ESC-50-master"


def run_variant(net, wav, use_rec, a=0.0, decay=0.9):
    env = net.band_energy(wav)
    w = net.w_base.copy()
    V = np.zeros(net.n)
    pd = np.zeros(net.n)
    prev_spk = np.zeros(net.n, dtype=bool)
    tr_pre = np.zeros(net.n, dtype=np.float32)
    tr_post = np.zeros(net.n, dtype=np.float32)
    c = np.zeros(net.n, int)
    stats = {"act": [], "syn": [], "spk": []}
    for t in range(net.nf):
        drive = env[t][net.ch]
        for _ in range(30):
            V0 = V.copy()
            act = (prev_spk[net.pre].astype(np.float32) if use_rec
                   else (V[net.pre] > 2.0).astype(np.float32))
            syn = np.bincount(net.post, weights=w * act * net.sg, minlength=net.n)
            if len(net.f_to):
                fld = FIELD * np.bincount(net.f_to, weights=pd[net.f_from] * net.f_decay,
                                          minlength=net.n)
            else:
                fld = np.zeros(net.n)
            V += (1.0 / net.tau_m) * (drive * 5.0 + syn * 0.05 + fld - V) - 0.01
            spk = V > 2.0
            V[spk] = 0.0
            pd[:] = np.abs(V - V0)
            c += spk.astype(int)
            stats["act"].append(float(act.mean()))
            stats["syn"].append(float(np.abs(syn).mean()))
            stats["spk"].append(float(spk.mean()))
            prev_spk = spk
            if a > 0:
                spkf = spk.astype(np.float32)
                tr_pre = decay * tr_pre + spkf
                tr_post = decay * tr_post + spkf
                w += a * spkf[net.post] * tr_pre[net.pre]
                w -= a * spkf[net.pre] * tr_post[net.post]
                np.clip(w, 0.0, 3.0, out=w)
    return c, {k: float(np.mean(v)) for k, v in stats.items()}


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
    cfgs = [("dead", False, 0.0), ("fix", True, 0.0), ("fix+A0.02", True, 0.02),
            ("fix+A0.2", True, 0.2)]
    out = {}
    for name, use_rec, a in cfgs:
        t0 = time.time()
        F, st = [], []
        for w_ in W:
            c, s = run_variant(net, w_, use_rec, a)
            F.append(c)
            st.append(s)
        F = np.array(F, dtype=np.float32)
        X = np.hstack([F, T])
        acc, std = ridge_acc(X, y, folds)
        m = {k: float(np.mean([s[k] for s in st])) for k in st[0]}
        out[name] = {"acc": round(acc, 4), "std": round(std, 4), "act": round(m["act"], 6),
                     "syn": round(m["syn"], 6), "fired": round(m["spk"], 5),
                     "secs": round(time.time() - t0, 0)}
        print(f"{name:10s} 准确率 {acc:.3f} ± {std:.3f}  平均act {m['act']:.5f}  "
              f"平均|syn| {m['syn']:.5f}  发放率 {m['spk']*100:.2f}%  ({out[name]['secs']:.0f}s)")

    (ROOT / "runs" / "recurrent_fix.json").write_text(
        json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print("\n→ runs/recurrent_fix.json")


if __name__ == "__main__":
    main()
