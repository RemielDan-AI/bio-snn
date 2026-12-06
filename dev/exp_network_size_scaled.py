"""扩大网络空间（正确做法）：N 翻倍时把耦合半径也缩小，保持每个神经元的「入度」不变。

问题：原 __init__ 里邻居半径写死 0.10（突触）/0.20（电场），
而神经元位置是 [0,1]³ 均匀分布——N 越大，每个神经元的邻居越多（入度 ∝ N），
于是激活比例被推到 100%、类间模式全被抹平（见 exp_network_size_lite）。

做法：半径按 N^(-1/3) 缩放（r ∝ N^-1/3 → 入度恒定）。
  N=1200, r_syn=0.100, r_fld=0.200  （原版，入度≈5 / 40）
  N=4800, r_syn=0.063, r_fld=0.126  （缩放后，入度≈5 / 40）

只测分布，不训练：激活比例、熵、余弦差、PC1、类均值相似度。

用法：python dev/exp_network_size_scaled.py
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "dev"))
from run_eval import load_snn  # noqa: E402

from scipy.io import wavfile    # noqa: E402
from scipy.signal import resample_poly  # noqa: E402

ESC = ROOT.parent / "audio-cnn" / "data" / "ESC-50-master"
SR = 8000
NF = 40
FIELD = 0.5
PER_CLASS = 3

CONFIGS = [
    (1200, 0.100, 0.200, "原版 N=1200"),
    (4800, 0.063, 0.126, "N=4800 + 半径缩放（入度不变）"),
]


def load_wav(p: Path) -> np.ndarray:
    fs, x = wavfile.read(p)
    x = x.astype(np.float32)
    if x.ndim > 1:
        x = x.mean(1)
    if fs != SR:
        g = np.gcd(SR, fs)
        x = resample_poly(x, SR // g, fs // g)
    return x / (np.abs(x).max() + 1e-9)


def build(Net, n, n_ch, r_syn, r_fld, seed=1):
    """复制原 __init__，但把两个半径做成参数。"""
    obj = Net.__new__(Net)
    r = np.random.default_rng(seed)
    obj.n, obj.nch, obj.nf, obj.tau_m = n, n_ch, NF, 20.0
    obj.pos = r.random((n, 3))
    obj.ch = r.integers(0, n_ch, n)
    obj.ch_freq = np.geomspace(100, 3500, n_ch)
    tree = cKDTree(obj.pos)
    nb = tree.query_ball_point(obj.pos, r_syn)
    pl, ql = [], []
    for i, cs in enumerate(nb):
        for j in cs:
            if j != i:
                pl.append(i)
                ql.append(j)
    obj.pre = np.array(pl, int)
    obj.post = np.array(ql, int)
    obj.w = np.ones(len(obj.pre))
    obj.is_e = np.ones(n, bool)
    obj.is_e[r.random(n) < 0.2] = False
    nb2 = tree.query_ball_point(obj.pos, r_fld)
    fl, ft, fd = [], [], []
    for i, cs in enumerate(nb2):
        for j in cs:
            if j == i:
                continue
            fl.append(i)
            ft.append(j)
            fd.append(np.linalg.norm(obj.pos[i] - obj.pos[j]))
    obj.f_from = np.array(fl, int)
    obj.f_to = np.array(ft, int)
    obj.f_decay = np.exp(-np.array(fd) / 0.10)
    obj.indeg_syn = len(obj.pre) / n
    obj.indeg_fld = len(obj.f_from) / n

    def band_energy(wav):
        T = obj.nf
        seglen = len(wav) // T
        env = np.zeros((T, obj.nch))
        from scipy.signal import butter, filtfilt
        for c in range(obj.nch):
            f0 = obj.ch_freq[c]
            lo = max(20, f0 * 0.7) / (SR / 2)
            hi = min(SR / 2 - 1, f0 * 1.4) / (SR / 2)
            if lo >= hi:
                continue
            b, a = butter(2, [lo, hi], btype="band")
            f = filtfilt(b, a, wav)
            for t in range(T):
                seg = f[t * seglen:(t + 1) * seglen]
                env[t, c] = np.abs(seg).mean() if len(seg) else 0
        return np.log1p(env * 100)

    def run(wav):
        env = band_energy(wav)
        V = np.zeros(obj.n)
        pd = np.zeros(obj.n)
        c = np.zeros(obj.n, int)
        for t in range(obj.nf):
            drive = env[t][obj.ch]
            for _ in range(30):
                V0 = V.copy()
                act = (V[obj.pre] > 2.0).astype(float)
                sg = np.where(obj.is_e[obj.pre], 1.0, -1.0)
                syn = np.bincount(obj.post, weights=obj.w * act * sg, minlength=obj.n)
                fld = FIELD * np.bincount(obj.f_to, weights=pd[obj.f_from] * obj.f_decay,
                                          minlength=obj.n)
                V += (1.0 / obj.tau_m) * (drive * 5.0 + syn * 0.05 + fld - V) - 0.01
                spk = V > 2.0
                V[spk] = 0.0
                pd[:] = np.abs(V - V0)
                c += spk.astype(int)
        return c

    obj.run = run
    return obj


def main() -> None:
    import csv
    rows = list(csv.DictReader(open(ESC / "meta" / "esc50.csv", encoding="utf-8")))
    classes = sorted({r["category"] for r in rows})
    by = {}
    for r in rows:
        by.setdefault(r["category"], []).append(ESC / "audio" / r["filename"])
    W, y = [], []
    for i, c in enumerate(classes):
        for p in by[c][:PER_CLASS]:
            W.append(load_wav(p))
            y.append(i)
    y = np.array(y)
    ns = load_snn(ESC)
    Net = ns["Net"]

    out = {}
    for n, r_syn, r_fld, label in CONFIGS:
        t0 = time.time()
        net = build(Net, n, 12, r_syn, r_fld)
        F = np.array([net.run(w) for w in W], dtype=np.float32)
        fired = (F > 0).mean(1) * n
        p = F / (F.sum(1, keepdims=True) + 1e-9)
        ent = -(p * np.log(p + 1e-12)).sum(1).mean() / np.log(n)
        G = F / (np.linalg.norm(F, axis=1, keepdims=True) + 1e-9)
        C = G @ G.T
        same = C[np.equal.outer(y, y) & ~np.eye(len(y), dtype=bool)].mean()
        diff = C[~np.equal.outer(y, y)].mean()
        cent = np.array([F[y == c].mean(0) for c in range(len(classes))])
        Cn = cent / (np.linalg.norm(cent, axis=1, keepdims=True) + 1e-9)
        CC = Cn @ Cn.T
        class_sim = CC[~np.eye(len(classes), dtype=bool)].mean()
        out[label] = {"n": n, "r_syn": r_syn, "indeg_syn": round(net.indeg_syn, 2),
                      "indeg_fld": round(net.indeg_fld, 1),
                      "fired_ratio": round(float(fired.mean() / n), 4),
                      "entropy_ratio": round(float(ent), 4),
                      "gap": round(float(same - diff), 4),
                      "class_mean_sim": round(float(class_sim), 4),
                      "secs": round(time.time() - t0, 0)}
        o = out[label]
        print(f"{label}: 入度 {o['indeg_syn']:.1f}/{o['indeg_fld']:.1f}  "
              f"激活 {o['fired_ratio']*100:.1f}%  熵比 {o['entropy_ratio']:.3f}  "
              f"余弦差 {o['gap']:.4f}  类均值相似 {o['class_mean_sim']:.4f}  ({o['secs']:.0f}s)")

    (ROOT / "runs" / "network_size_scaled.json").write_text(
        json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print("\n→ runs/network_size_scaled.json")


if __name__ == "__main__":
    main()
