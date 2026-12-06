"""扩大网络空间（轻量版）：只测特征分布，不训练。

每个 N 只取 ESC 每类 3 条（150 条），测：
  激活比例（多少神经元会发放）、激活熵、同类/异类余弦差、
  PC1 方差、各类质心贡献比、类均值激活向量的两两相似度

N ∈ {1200, 2400, 4800}，其余不变（n_ch=12、n_frames=40、tau_m=20、field 0.5）。

用法：python dev/exp_network_size_lite.py
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "dev"))
from run_eval import load_snn, load_temporal  # noqa: E402

from scipy.io import wavfile                   # noqa: E402
from scipy.signal import resample_poly         # noqa: E402

ESC = ROOT.parent / "audio-cnn" / "data" / "ESC-50-master"
SR = 8000
NF = 40
FIELD = 0.5
SIZES = (1200, 2400, 4800)
PER_CLASS = 3


def load_wav(p: Path) -> np.ndarray:
    fs, x = wavfile.read(p)
    x = x.astype(np.float32)
    if x.ndim > 1:
        x = x.mean(1)
    if fs != SR:
        g = np.gcd(SR, fs)
        x = resample_poly(x, SR // g, fs // g)
    return x / (np.abs(x).max() + 1e-9)


def make_class(Net):
    class N(Net):
        def run(self, wav):
            env = self.band_energy(wav)
            V = np.zeros(self.n)
            pd = np.zeros(self.n)
            c = np.zeros(self.n, int)
            for t in range(self.nf):
                drive = env[t][self.ch]
                for _ in range(30):
                    V0 = V.copy()
                    act = (V[self.pre] > 2.0).astype(float)
                    sg = np.where(self.is_e[self.pre], 1.0, -1.0)
                    syn = np.bincount(self.post, weights=self.w * act * sg, minlength=self.n)
                    fld = FIELD * np.bincount(self.f_to, weights=pd[self.f_from] * self.f_decay,
                                              minlength=self.n)
                    V += (1.0 / self.tau_m) * (drive * 5.0 + syn * 0.05 + fld - V) - 0.01
                    spk = V > 2.0
                    V[spk] = 0.0
                    pd[:] = np.abs(V - V0)
                    c += spk.astype(int)
            return c

    return N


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
    print(f"{len(W)} 条（每类 {PER_CLASS}）")

    ns = load_snn(ESC)
    Net = ns["Net"]
    out = {}
    for N in SIZES:
        t0 = time.time()
        net = make_class(Net)(n=N, n_ch=12, n_frames=NF, tau_m=20.0, seed=1)
        F = np.array([net.run(w) for w in W], dtype=np.float32)
        fired = (F > 0).mean(1) * N
        p = F / (F.sum(1, keepdims=True) + 1e-9)
        ent = -(p * np.log(p + 1e-12)).sum(1).mean() / np.log(N)
        G = F / (np.linalg.norm(F, axis=1, keepdims=True) + 1e-9)
        C = G @ G.T
        same = C[np.equal.outer(y, y) & ~np.eye(len(y), dtype=bool)].mean()
        diff = C[~np.equal.outer(y, y)].mean()
        Fc = F - F.mean(0)
        Fn = Fc / (np.linalg.norm(Fc, axis=1, keepdims=True) + 1e-9)
        s = np.linalg.svd(Fn, compute_uv=False) ** 2
        pc1 = s[0] / s.sum()
        cent = np.array([F[y == c].mean(0) for c in range(len(classes))])
        contrib = np.linalg.norm(cent - F.mean(0), axis=1) ** 2
        # 类均值激活向量的两两相似度（越小说明类间激活模式越区分得开）
        Cn = cent / (np.linalg.norm(cent, axis=1, keepdims=True) + 1e-9)
        CC = Cn @ Cn.T
        class_sim = CC[~np.eye(len(classes), dtype=bool)].mean()

        out[N] = {"fired_ratio": round(float(fired.mean() / N), 4),
                  "entropy_ratio": round(float(ent), 4),
                  "same_cos": round(float(same), 4), "diff_cos": round(float(diff), 4),
                  "gap": round(float(same - diff), 4), "pc1": round(float(pc1), 3),
                  "centroid_contrib_ratio": round(float(contrib.max() / (contrib.min() + 1e-9)), 1),
                  "class_mean_sim": round(float(class_sim), 4),
                  "secs": round(time.time() - t0, 0)}
        o = out[N]
        print(f"N={N:5d}  激活 {o['fired_ratio']*100:5.1f}%  熵比 {o['entropy_ratio']:.3f}  "
              f"余弦差 {o['gap']:.4f}  PC1 {o['pc1']:.3f}  "
              f"质心贡献比 {o['centroid_contrib_ratio']:.1f}  类均值相似 {o['class_mean_sim']:.4f}  "
              f"({o['secs']:.0f}s)")

    (ROOT / "runs" / "network_size_lite.json").write_text(
        json.dumps({str(k): v for k, v in out.items()}, ensure_ascii=False, indent=2),
        encoding="utf-8")
    print("\n→ runs/network_size_lite.json")


if __name__ == "__main__":
    main()
