"""全带宽输入：把重采样从 8 kHz 提到 32 kHz（奈奎斯特 16 kHz），覆盖 99.8% 的能量。

背景：ESC-50 原始 44.1 kHz，能量分布
  0–4 kHz 87.0% | 4–8 kHz 8.9% | 8–16 kHz 3.9% | 16–22 kHz 0.2%
之前重采样到 8 kHz → 只保留 87%，丢掉了开罐（52%）、闹钟（41%）、篝火（27%）的关键内容。

本实验对比（N=330、STDP、drive2/syn1、官方 5 折、MLP 读出）：
  A  8 kHz，12 带 geomspace(100, 3500)（现行）
  B  32 kHz，12 带 geomspace(100, 16000)
  C  32 kHz，16 带 geomspace(100, 16000)
时间特征块（48 维）三个配置共用，保证只比较网络输入部分。

用法：python dev/exp_fullband.py
"""
from __future__ import annotations

import json
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy.signal import butter, filtfilt, resample_poly
from scipy.io import wavfile

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "dev"))
from official_eval import load_esc, official_folds, eval_both  # noqa: E402
from run_eval import load_temporal  # noqa: E402
from exp_fast_stdp import FastSTDPNet, NF, FIELD  # noqa: E402

ESC = ROOT.parent / "audio-cnn" / "data" / "ESC-50-master"
N, L = 330, (330 / 1200.0) ** (1 / 3)
DG, SG, AP, AM, TAU = 2.0, 1.0, 0.4, 0.2, 2.4


def load_wav_sr(p: Path, sr: int) -> np.ndarray:
    fs, x = wavfile.read(p)
    x = x.astype(np.float32)
    if x.ndim > 1:
        x = x.mean(1)
    if fs != sr:
        g = np.gcd(sr, fs)
        x = resample_poly(x, sr // g, fs // g)
    return x / (np.abs(x).max() + 1e-9)


class NetBand(FastSTDPNet):
    """可按采样率与频带范围配置的网络。"""

    def __init__(self, n=N, n_ch=12, L=L, seed=1, sr=8000, fmin=100.0, fmax=3500.0):
        super().__init__(n=n, n_ch=n_ch, L=L, seed=seed, a_plus=0.0)
        self.sr = sr
        self.ch_freq = np.geomspace(fmin, fmax, n_ch)

    def band_energy(self, wav):
        T = self.nf
        seglen = len(wav) // T
        env = np.zeros((T, self.nch))
        for c in range(self.nch):
            f0 = self.ch_freq[c]
            lo = max(20, f0 * 0.7) / (self.sr / 2)
            hi = min(self.sr / 2 - 1, f0 * 1.4) / (self.sr / 2)
            if lo >= hi:
                continue
            b, a = butter(2, [lo, hi], btype="band")
            f = filtfilt(b, a, wav)
            for t in range(T):
                seg = f[t * seglen:(t + 1) * seglen]
                env[t, c] = np.abs(seg).mean() if len(seg) else 0
        return np.log1p(env * 100)


def run_one(net, wav):
    env = net.band_energy(wav)
    w = net.w_base.copy()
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
            np.clip(w, 0.05, 3.0, out=w)
            tp = d * tp + sf
            tq = d * tq + sf
            prev = spk
    return c


def main() -> None:
    classes, y, fold_of = load_esc(ESC / "meta" / "esc50.csv")
    folds = official_folds(fold_of)
    nC = len(classes)
    import csv
    rows = list(csv.DictReader(open(ESC / "meta" / "esc50.csv", encoding="utf-8")))
    by = defaultdict(list)
    for r in rows:
        by[r["category"]].append(ESC / "audio" / r["filename"])
    paths = [p for c in classes for p in by[c]]

    temporal = load_temporal(ESC)["temporal_feats"]
    W8 = [load_wav_sr(p, 8000) for p in paths]
    T = np.array([temporal(w, n_frames=NF) for w in W8], dtype=np.float32)

    cfgs = [
        ("A 8k/12带(100-3500)", dict(sr=8000, n_ch=12, fmin=100, fmax=3500), "feat_fullband_A"),
        ("B 32k/12带(100-16000)", dict(sr=32000, n_ch=12, fmin=100, fmax=16000), "feat_fullband_B"),
        ("C 32k/16带(100-16000)", dict(sr=32000, n_ch=16, fmin=100, fmax=16000), "feat_fullband_C"),
    ]
    out = {}
    for name, kw, key in cfgs:
        cache = ROOT / "runs" / f"{key}.npz"
        t0 = time.time()
        if cache.exists():
            Fb = np.load(cache)["F"]
            print(f"{name}: 复用缓存", end="  ")
        else:
            net = NetBand(n=N, n_ch=kw["n_ch"], L=L, seed=1, sr=kw["sr"],
                          fmin=kw["fmin"], fmax=kw["fmax"])
            if kw["sr"] == 8000:
                W = W8
            else:
                W = [load_wav_sr(p, kw["sr"]) for p in paths]
            Fb = np.array([run_one(net, w) for w in W], dtype=np.float32)
            np.savez_compressed(cache, F=Fb)
            print(f"{name}: 提取 {time.time()-t0:.0f}s", end="  ")
        X = np.hstack([Fb, T])
        r = eval_both(X, y, nC, folds)
        out[name] = r
        print(f"ridge {r['ridge']:.3f}  MLP {r['mlp']:.3f} ± {r['mlp_std']:.3f}  "
              f"发放 {(Fb>0).mean()*100:.1f}%  维度 {X.shape[1]}")

    (ROOT / "runs" / "fullband.json").write_text(
        json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print("\n→ runs/fullband.json")


if __name__ == "__main__":
    main()
