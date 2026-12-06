"""输入滤波器还能不能提升：手写几组有依据的频带布局，全量 50 类对比。

候选（都走完整 SNN + MLP 读出、官方 5 折）：
  当前   对数间隔 8 带，100–3500 Hz，带宽 f0×[0.7,1.4]（1 个八度）
  MEL8   mel 间隔 8 带（低频更密，模仿耳蜗）
  MEL16  mel 间隔 16 带
  WIDE   对数 8 带，但带宽 f0×[0.5,2.0]（2 个八度，更宽）
  NARROW 对数 8 带，带宽 f0×[0.8,1.25]（更窄）

设计依据：
  - 人类听觉在低频的分辨率更高 → mel 间隔把更多带放在低频
  - 带宽决定「带内平均多少频率」→ 宽带宽=高信噪比但低分辨率
  - 上一轮 ES 在 200 条子集上把 3 个带挤到 169–238 Hz，说明低频确实更关键

用法：python dev/exp_filterbank_design.py
"""
from __future__ import annotations

import json
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy.signal import butter, filtfilt

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "dev"))
from official_eval import load_esc, official_folds, eval_both  # noqa: E402
from run_eval import load_temporal  # noqa: E402
from exp_fast_stdp import FastSTDPNet, NF, FIELD  # noqa: E402
from exp_fullband import load_wav_sr  # noqa: E402

ESC = ROOT.parent / "audio-cnn" / "data" / "ESC-50-master"
SR, N, L = 8000, 330, (330 / 1200.0) ** (1 / 3)
DG, SG, AP, AM, TAU = 2.0, 1.0, 0.4, 0.2, 2.4


def mel(f):
    return 2595.0 * np.log10(1.0 + f / 700.0)


def imel(m):
    return 700.0 * (10 ** (m / 2595.0) - 1.0)


def centers_for(kind, n_ch):
    if kind == "log":
        return np.geomspace(100, 3500, n_ch)
    if kind == "mel":
        m = np.linspace(mel(100), mel(3500), n_ch)
        return imel(m)
    raise ValueError(kind)


def build_net(kind, n_ch, wfac_lo, wfac_hi, seed=1):
    net = FastSTDPNet(n=N, n_ch=n_ch, L=L, seed=seed, a_plus=AP)
    net.ch_freq = centers_for(kind, n_ch)
    net.wfac_lo, net.wfac_hi = wfac_lo, wfac_hi
    return net


def band_energy(wav, net):
    nf, nch = NF, net.nch
    seg = len(wav) // nf
    env = np.zeros((nf, nch), dtype=np.float32)
    for c in range(nch):
        f0 = net.ch_freq[c]
        lo = max(20.0, f0 * net.wfac_lo) / (SR / 2)
        hi = min(SR / 2 - 1, f0 * net.wfac_hi) / (SR / 2)
        if lo >= hi:
            continue
        b, a = butter(2, [lo, hi], btype="band")
        f = filtfilt(b, a, wav)
        for t in range(nf):
            s = f[t * seg:(t + 1) * seg]
            env[t, c] = np.abs(s).mean() if len(s) else 0
    return np.log1p(env * 100)


def run_snn(net, env):
    w = net.w_base.copy()
    V = np.zeros(net.n)
    pd = np.zeros(net.n)
    prev = np.zeros(net.n, dtype=bool)
    tp = np.zeros(net.n, np.float32)
    tq = np.zeros(net.n, np.float32)
    d = float(np.exp(-1.0 / TAU))
    c = np.zeros(net.n, int)
    for t in range(NF):
        drive = env[t][net.ch]
        for _ in range(30):
            V0 = V.copy()
            act = prev[net.pre].astype(np.float32)
            syn = np.bincount(net.post, weights=w * act * net.sg, minlength=net.n)
            fld = FIELD * np.bincount(net.f_to, weights=pd[net.f_from] * net.f_decay,
                                      minlength=net.n) if len(net.f_to) else np.zeros(net.n)
            V += (1.0 / net.tau_m) * (drive * DG + syn * SG + fld - V) - 0.01
            spk = V > 2.0
            V[spk] = 0.0
            pd[:] = np.abs(V - V0)
            c += spk.astype(int)
            sf = spk.astype(np.float32)
            w += AP * sf[net.post] * tp[net.pre]
            w -= AM * sf[net.pre] * tq[net.post]
            np.clip(w, 0.05, 8.0, out=w)
            tp = d * tp + sf
            tq = d * tq + sf
            prev = spk
    return c


CFGS = [
    ("当前 log8 宽[0.7,1.4]", dict(kind="log", n_ch=8, lo=0.7, hi=1.4)),
    ("MEL8 宽[0.7,1.4]", dict(kind="mel", n_ch=8, lo=0.7, hi=1.4)),
    ("MEL16 宽[0.7,1.4]", dict(kind="mel", n_ch=16, lo=0.7, hi=1.4)),
    ("log8 宽[0.5,2.0](2 八度)", dict(kind="log", n_ch=8, lo=0.5, hi=2.0)),
    ("log8 宽[0.8,1.25](窄)", dict(kind="log", n_ch=8, lo=0.8, hi=1.25)),
]


def main() -> None:
    classes, y, fold_of = load_esc()
    folds = official_folds(fold_of)
    nC = len(classes)
    import csv
    rows = list(csv.DictReader(open(ESC / "meta" / "esc50.csv", encoding="utf-8")))
    by = defaultdict(list)
    for r in rows:
        by[r["category"]].append(ESC / "audio" / r["filename"])
    paths = [p for c in classes for p in by[c]]
    W = [load_wav_sr(p, SR) for p in paths]
    temporal = load_temporal(ESC)["temporal_feats"]
    T = np.array([temporal(w, n_frames=NF) for w in W], dtype=np.float32)

    out = {}
    for name, cfg in CFGS:
        tag = name.split()[0] + f"_{cfg['n_ch']}_{cfg['lo']}_{cfg['hi']}"
        cache = ROOT / "runs" / f"feat_fb_{tag}.npz"
        t0 = time.time()
        net = build_net(cfg["kind"], cfg["n_ch"], cfg["lo"], cfg["hi"])
        if cache.exists():
            F = np.load(cache)["F"]
        else:
            F = np.array([run_snn(net, band_energy(w, net)) for w in W], dtype=np.float32)
            np.savez_compressed(cache, F=F)
        r = eval_both(np.hstack([F, T]), y, nC, folds)
        out[name] = {"mlp": r["mlp"], "std": r["mlp_std"],
                     "centers": [int(c) for c in net.ch_freq],
                     "fired": round(float((F > 0).mean()), 4)}
        print(f"{name:26s} MLP {r['mlp']:.3f} ± {r['mlp_std']:.3f}  "
              f"发放 {(F>0).mean()*100:5.1f}%  ({time.time()-t0:.0f}s)")
        print(f"   中心 {np.round(net.ch_freq,0).astype(int)}")

    (ROOT / "runs" / "filterbank_design.json").write_text(
        json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print("\n→ runs/filterbank_design.json")


if __name__ == "__main__":
    main()
