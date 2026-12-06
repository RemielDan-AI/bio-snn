"""扩大网络所在的空间：神经元分布更稀疏，连接自然变少。

原实现在 [0,1]³ 里撒 N 个神经元，半径写死 0.10（突触）/0.20（电场）。
把空间放大到 [0,L]³（神经元数 N 不变）→ 密度 ∝ 1/L³ → 入度自然下降，
而且真实距离变大 → 电场衰减 exp(-d/0.10) 也随之变弱。

扫描 L ∈ {1.0, 1.4, 1.8, 2.2}（N=1200 固定），测：
  入度、激活比例、激活熵、同类/异类余弦差、类均值相似度、平均场强

用法：python dev/exp_space_size.py
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree
from scipy.signal import butter, filtfilt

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
N_NEURONS = 1200
R_SYN, R_FLD = 0.10, 0.20
SPACES = (1.0, 1.4, 1.8, 2.2)


def load_wav(p: Path) -> np.ndarray:
    fs, x = wavfile.read(p)
    x = x.astype(np.float32)
    if x.ndim > 1:
        x = x.mean(1)
    if fs != SR:
        g = np.gcd(SR, fs)
        x = resample_poly(x, SR // g, fs // g)
    return x / (np.abs(x).max() + 1e-9)


class NetSpace:
    def __init__(self, n=1200, n_ch=12, L=1.0, seed=1):
        r = np.random.default_rng(seed)
        self.n, self.nch, self.nf, self.tau_m = n, n_ch, NF, 20.0
        self.pos = r.random((n, 3)) * L
        self.ch = r.integers(0, n_ch, n)
        self.ch_freq = np.geomspace(100, 3500, n_ch)
        tree = cKDTree(self.pos)
        nb = tree.query_ball_point(self.pos, R_SYN)
        pl, ql = [], []
        for i, cs in enumerate(nb):
            for j in cs:
                if j != i:
                    pl.append(i)
                    ql.append(j)
        self.pre = np.array(pl, int)
        self.post = np.array(ql, int)
        self.w = np.ones(len(self.pre))
        self.is_e = np.ones(n, bool)
        self.is_e[r.random(n) < 0.2] = False
        nb2 = tree.query_ball_point(self.pos, R_FLD)
        fl, ft, fd = [], [], []
        for i, cs in enumerate(nb2):
            for j in cs:
                if j == i:
                    continue
                fl.append(i)
                ft.append(j)
                fd.append(np.linalg.norm(self.pos[i] - self.pos[j]))
        self.f_from = np.array(fl, int)
        self.f_to = np.array(ft, int)
        self.f_decay = np.exp(-np.array(fd) / 0.10)
        self.indeg_syn = len(self.pre) / n
        self.indeg_fld = len(self.f_from) / n
        self.field_norm = float(self.f_decay.sum() / max(n, 1))
        self.connected = self.indeg_syn > 0

    def band_energy(self, wav):
        T = self.nf
        seglen = len(wav) // T
        env = np.zeros((T, self.nch))
        for c in range(self.nch):
            f0 = self.ch_freq[c]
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

    def run(self, wav):
        env = self.band_energy(wav)
        V = np.zeros(self.n)
        pd = np.zeros(self.n)
        c = np.zeros(self.n, int)
        fld_abs = 0.0
        steps = 0
        for t in range(self.nf):
            drive = env[t][self.ch]
            for _ in range(30):
                V0 = V.copy()
                act = (V[self.pre] > 2.0).astype(float)
                sg = np.where(self.is_e[self.pre], 1.0, -1.0)
                syn = np.bincount(self.post, weights=self.w * act * sg, minlength=self.n)
                if len(self.f_to):
                    fld = FIELD * np.bincount(self.f_to, weights=pd[self.f_from] * self.f_decay,
                                              minlength=self.n)
                else:
                    fld = np.zeros(self.n)
                fld_abs += float(np.abs(fld).mean())
                steps += 1
                V += (1.0 / self.tau_m) * (drive * 5.0 + syn * 0.05 + fld - V) - 0.01
                spk = V > 2.0
                V[spk] = 0.0
                pd[:] = np.abs(V - V0)
                c += spk.astype(int)
        self.last_field = fld_abs / max(steps, 1)
        return c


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
    print(f"{len(W)} 条（每类 {PER_CLASS}），N={N_NEURONS} 固定，只改空间边长 L")

    out = {}
    for L in SPACES:
        t0 = time.time()
        net = NetSpace(N_NEURONS, 12, L=L, seed=1)
        if net.indeg_syn < 1:
            print(f"L={L}: 入度 {net.indeg_syn:.2f} —— 图太稀疏，跳过")
            out[f"L{L}"] = {"indeg_syn": round(net.indeg_syn, 2), "skipped": True}
            continue
        F = np.array([net.run(w) for w in W], dtype=np.float32)
        fired = (F > 0).mean(1) * N_NEURONS
        p = F / (F.sum(1, keepdims=True) + 1e-9)
        ent = -(p * np.log(p + 1e-12)).sum(1).mean() / np.log(N_NEURONS)
        G = F / (np.linalg.norm(F, axis=1, keepdims=True) + 1e-9)
        C = G @ G.T
        same = C[np.equal.outer(y, y) & ~np.eye(len(y), dtype=bool)].mean()
        diff = C[~np.equal.outer(y, y)].mean()
        cent = np.array([F[y == c].mean(0) for c in range(len(classes))])
        Cn = cent / (np.linalg.norm(cent, axis=1, keepdims=True) + 1e-9)
        CC = Cn @ Cn.T
        class_sim = float(CC[~np.eye(len(classes), dtype=bool)].mean())
        out[f"L{L}"] = {"indeg_syn": round(net.indeg_syn, 2), "indeg_fld": round(net.indeg_fld, 1),
                        "field_norm": round(net.field_norm, 3),
                        "fired_ratio": round(float(fired.mean() / N_NEURONS), 4),
                        "entropy_ratio": round(float(ent), 4),
                        "gap": round(float(same - diff), 4),
                        "class_mean_sim": round(class_sim, 4),
                        "mean_field": round(float(net.last_field), 3),
                        "secs": round(time.time() - t0, 0)}
        o = out[f"L{L}"]
        print(f"L={L:.1f}  入度 {o['indeg_syn']:5.2f}  场源 {o['indeg_fld']:5.1f}  "
              f"场强 {o['mean_field']:.3f}  激活 {o['fired_ratio']*100:5.1f}%  "
              f"熵比 {o['entropy_ratio']:.3f}  余弦差 {o['gap']:.4f}  "
              f"类均值相似 {o['class_mean_sim']:.4f}  ({o['secs']:.0f}s)")

    (ROOT / "runs" / "space_size.json").write_text(
        json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print("\n→ runs/space_size.json")


if __name__ == "__main__":
    main()
