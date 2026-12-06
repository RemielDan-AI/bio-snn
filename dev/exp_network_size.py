"""扩大网络空间：神经元数 N 对特征分布的影响。

假设（作者的）：类别增多时，神经元激活无法分布开 → 网络有「类别容量」上限；
不均衡下少数类的特征占比被摊薄，MLP 收不到；均衡能把它们展示出来。
这里直接扫 N，看激活分布和可分性怎么变。

N ∈ {1200, 2400, 4800}（原版 1200），其余不变：n_ch=12、n_frames=40、tau_m=20、field 0.5。

指标：
  1. 激活分布：每个样本平均发多少个神经元（占 N 的比例）、激活向量的熵
  2. 可分性：同类/异类余弦差、between/within 散度比、PC1 方差
  3. 「少数类特征占比」：各类质心在总方差里的贡献（最大类 vs 最小类之比）
  4. 下游：50 类均衡 5 折准确率

用法：python dev/exp_network_size.py
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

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
    Y1 = np.eye(len(classes), dtype=np.float32)[y]
    idx = np.random.default_rng(42).permutation(len(y))
    parts = np.array_split(idx, 5)

    ns = load_snn(ESC)
    Net, temporal = ns["Net"], load_temporal(ESC)["temporal_feats"]

    out = {}
    for N in SIZES:
        t0 = time.time()
        cache = ROOT / "runs" / f"feat_esc_N{N}.npy"
        if cache.exists():
            F = np.load(cache)
            print(f"N={N}: 复用缓存 {F.shape}")
        else:
            net = make_class(Net)(n=N, n_ch=12, n_frames=NF, tau_m=20.0, seed=1)
            F = np.array([np.concatenate([net.run(w), temporal(w, n_frames=NF)]) for w in W],
                         dtype=np.float32)
            np.save(cache, F)
            print(f"N={N}: 特征 {F.shape} ({time.time()-t0:.0f}s)")

        # 激活分布（只看神经元部分，不含 48 维时间特征）
        act = F[:, :N]
        fired = (act > 0).mean(1) * N              # 每个样本平均激活的神经元数
        p = act / (act.sum(1, keepdims=True) + 1e-9)
        ent = -(p * np.log(p + 1e-12)).sum(1).mean() / np.log(N)

        # 可分性
        G = F / (np.linalg.norm(F, axis=1, keepdims=True) + 1e-9)
        C = G @ G.T
        same = C[np.equal.outer(y, y) & ~np.eye(len(y), dtype=bool)].mean()
        diff = C[~np.equal.outer(y, y)].mean()
        Fc = F - F.mean(0)
        Fn = Fc / (np.linalg.norm(Fc, axis=1, keepdims=True) + 1e-9)
        s = np.linalg.svd(Fn, compute_uv=False) ** 2
        pc1 = s[0] / s.sum()

        # 各类质心在总方差里的贡献
        cent = np.array([F[y == c].mean(0) for c in range(len(classes))])
        contrib = np.linalg.norm(cent - F.mean(0), axis=1) ** 2
        ratio = float(contrib.max() / (contrib.min() + 1e-9))

        # 下游（均衡采样，线性探针，5 折）
        accs = []
        for f in range(5):
            np.random.seed(1000 + f)
            torch.manual_seed(1000 + f)
            tr, te = np.concatenate([parts[j] for j in range(5) if j != f]), parts[f]
            mu, sd = F[tr].mean(0), F[tr].std(0) + 1e-6
            A = torch.tensor((F[tr] - mu) / sd, dtype=torch.float32)
            yt = torch.tensor(Y1[tr])
            lab = Y1[tr].argmax(1)
            cnt = np.bincount(lab, minlength=len(classes)).astype(np.float64)
            w = 1.0 / np.maximum(cnt[lab], 1)
            w = w / w.sum()
            m = nn.Linear(F.shape[1], len(classes))
            opt = torch.optim.Adam(m.parameters(), lr=5e-4, weight_decay=1e-3)
            lossf = nn.BCEWithLogitsLoss()
            for ep in range(60):
                perm = torch.from_numpy(np.random.choice(len(A), size=len(A), replace=True, p=w))
                for i in range(0, len(perm), 256):
                    ii = perm[i:i + 256]
                    loss = lossf(m(A[ii]), yt[ii])
                    opt.zero_grad(set_to_none=True)
                    loss.backward()
                    opt.step()
            m.eval()
            with torch.no_grad():
                pr = m(torch.tensor((F[te] - mu) / sd, dtype=torch.float32)).argmax(1).numpy()
            accs.append(float(np.mean(pr == y[te])))

        out[N] = {"fired_neurons": round(float(fired.mean()), 1),
                  "fired_ratio": round(float(fired.mean() / N), 4),
                  "entropy_ratio": round(float(ent), 4),
                  "same_cos": round(float(same), 4), "diff_cos": round(float(diff), 4),
                  "gap": round(float(same - diff), 4), "pc1": round(float(pc1), 3),
                  "centroid_contrib_ratio": round(ratio, 2),
                  "cv_acc": round(float(np.mean(accs)), 4),
                  "seconds": round(time.time() - t0, 0)}
        print(f"  激活神经元 {out[N]['fired_neurons']:.0f}/{N} ({out[N]['fired_ratio']*100:.1f}%)  "
              f"熵比 {out[N]['entropy_ratio']:.3f}  余弦差 {out[N]['gap']:.4f}  PC1 {out[N]['pc1']:.3f}  "
              f"质心贡献比 {out[N]['centroid_contrib_ratio']:.1f}  50类CV {out[N]['cv_acc']:.3f}")

    (ROOT / "runs" / "network_size.json").write_text(
        json.dumps({str(k): v for k, v in out.items()}, ensure_ascii=False, indent=2),
        encoding="utf-8")
    print("\n→ runs/network_size.json")


if __name__ == "__main__":
    main()
