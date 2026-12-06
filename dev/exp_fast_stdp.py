"""快速 STDP（fast weights）：STDP 只在本次输入内生效，样本结束即丢弃。

动机（作者的）：把 STDP 当成类似 KV 缓存的「临时权重」——不是学网络参数，
而是在**这一次前向**里动态调制突触强度，参与当前样本的计算，结束后复位。
类似 transformer 每层只改隐藏状态、不改权重。

实现：
  w_fast = w_base（全 1），每个**样本开始时**重置为 w_base
  每个时间步：
    trace_pre  = decay·trace_pre  + spike
    trace_post = decay·trace_post + spike
    w_fast += A+ · spike[post] · trace_pre[pre]
    w_fast -= A− · spike[pre]  · trace_post[post]
    w_fast 裁剪到 [w_min, w_max]
  用 w_fast 计算本步的突触电流；样本结束丢弃 w_fast

配置：A+ = A− ∈ {0（基线）, 0.02, 0.05, 0.2}，decay=0.9，N=330，L=0.65。

评估：ESC 50 类 × 40，全维 ridge(λ=10)，5 折；并报特征统计。

用法：python dev/exp_fast_stdp.py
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
from scipy.spatial import cKDTree  # noqa: E402
from scipy.signal import butter, filtfilt  # noqa: E402
from scipy.io import wavfile  # noqa: E402
from scipy.signal import resample_poly  # noqa: E402

ESC = ROOT.parent / "audio-cnn" / "data" / "ESC-50-master"
SR = 8000
NF = 40
FIELD = 0.5
N, L = 330, (330 / 1200.0) ** (1 / 3)
A_LIST = (0.0, 0.02, 0.05, 0.2)
DECAY = 0.9
W_MIN, W_MAX = 0.0, 3.0


def load_wav(p: Path) -> np.ndarray:
    fs, x = wavfile.read(p)
    x = x.astype(np.float32)
    if x.ndim > 1:
        x = x.mean(1)
    if fs != SR:
        g = np.gcd(SR, fs)
        x = resample_poly(x, SR // g, fs // g)
    return x / (np.abs(x).max() + 1e-9)


class FastSTDPNet:
    """和 NetSpace 同构，但突触权重每个样本重置 + 样本内 STDP 调制。"""

    def __init__(self, n=N, n_ch=12, L=L, seed=1, a_plus=0.0, a_minus=None):
        r = np.random.default_rng(seed)
        self.n, self.nch, self.nf, self.tau_m = n, n_ch, NF, 20.0
        self.pos = r.random((n, 3)) * L
        self.ch = r.integers(0, n_ch, n)
        self.ch_freq = np.geomspace(100, 3500, n_ch)
        tree = cKDTree(self.pos)
        nb = tree.query_ball_point(self.pos, 0.10)
        pl, ql = [], []
        for i, cs in enumerate(nb):
            for j in cs:
                if j != i:
                    pl.append(i)
                    ql.append(j)
        self.pre = np.array(pl, int)
        self.post = np.array(ql, int)
        self.w_base = np.ones(len(self.pre), dtype=np.float32)
        self.is_e = np.ones(n, bool)
        self.is_e[r.random(n) < 0.2] = False
        self.sg = np.where(self.is_e[self.pre], 1.0, -1.0).astype(np.float32)
        nb2 = tree.query_ball_point(self.pos, 0.20)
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
        self.indeg = len(self.pre) / n
        self.a_plus = a_plus
        self.a_minus = a_plus if a_minus is None else a_minus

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
        w = self.w_base.copy()                  # ← 每个样本重置（fast weights）
        V = np.zeros(self.n)
        pd = np.zeros(self.n)
        tr_pre = np.zeros(self.n, dtype=np.float32)
        tr_post = np.zeros(self.n, dtype=np.float32)
        c = np.zeros(self.n, int)
        for t in range(self.nf):
            drive = env[t][self.ch]
            for _ in range(30):
                V0 = V.copy()
                act = (V[self.pre] > 2.0).astype(np.float32)
                syn = np.bincount(self.post, weights=w * act * self.sg, minlength=self.n)
                if len(self.f_to):
                    fld = FIELD * np.bincount(self.f_to, weights=pd[self.f_from] * self.f_decay,
                                              minlength=self.n)
                else:
                    fld = np.zeros(self.n)
                V += (1.0 / self.tau_m) * (drive * 5.0 + syn * 0.05 + fld - V) - 0.01
                spk = V > 2.0
                V[spk] = 0.0
                pd[:] = np.abs(V - V0)
                c += spk.astype(int)
                spkf = spk.astype(np.float32)
                tr_pre = DECAY * tr_pre + spkf
                tr_post = DECAY * tr_post + spkf
                if self.a_plus > 0:
                    # post 发放时，其来自「刚发放过的 pre」的突触增强
                    w += self.a_plus * spkf[self.post] * tr_pre[self.pre]
                    # pre 发放时，其到「刚发放过的 post」的突触减弱
                    w -= self.a_minus * spkf[self.pre] * tr_post[self.post]
                    np.clip(w, W_MIN, W_MAX, out=w)
        return c, w


def ridge_acc(X, y, folds, lam=10.0, nC=50):
    accs = []
    for tr, te in folds:
        mu, sd = X[tr].mean(0), X[tr].std(0) + 1e-6
        A, B = (X[tr] - mu) / sd, (X[te] - mu) / sd
        Ytr = np.eye(nC)[y[tr]]
        W = np.linalg.solve(A.T @ A + lam * np.eye(A.shape[1]), A.T @ Ytr)
        accs.append(float(np.mean((B @ W).argmax(1) == y[te])))
    return float(np.mean(accs)), float(np.std(accs))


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

    out = {}
    print(f"N={N}  L={L:.2f}  每神经元入度 ≈ {len(FastSTDPNet.__mro__[0](a_plus=0).pre)/N:.2f}")
    for a in A_LIST:
        t0 = time.time()
        net = FastSTDPNet(a_plus=a)
        F, wdel = [], []
        for w_ in W:
            c, wf = net.run(w_)
            F.append(c)
            wdel.append(float(np.abs(wf - net.w_base).mean()))
        F = np.array(F, dtype=np.float32)
        X = np.hstack([F, T])
        acc, std = ridge_acc(X, y, folds)
        stat = {"a": a, "acc": round(acc, 4), "std": round(std, 4),
                "fired": round(float((F > 0).mean()), 4),
                "mean_w_change": round(float(np.mean(wdel)), 4),
                "eta2_sum": round(float(_eta2(X, y).sum()), 1),
                "secs": round(time.time() - t0, 0)}
        out[a] = stat
        print(f"A±={a:5.2f}  准确率 {acc:.3f} ± {std:.3f}  激活 {stat['fired']*100:.1f}%  "
              f"平均权重变化 {stat['mean_w_change']:.4f}  ({stat['secs']:.0f}s)")

    (ROOT / "runs" / "fast_stdp.json").write_text(
        json.dumps({str(k): v for k, v in out.items()}, ensure_ascii=False, indent=2),
        encoding="utf-8")
    print("\n→ runs/fast_stdp.json")


def _eta2(X, y, nC=50):
    grand = X.mean(0)
    ss_tot = ((X - grand) ** 2).sum(0) + 1e-9
    ss_b = np.zeros(X.shape[1])
    for c in range(nC):
        m = X[y == c].mean(0)
        ss_b += (m - grand) ** 2 * (y == c).sum()
    return ss_b / ss_tot


if __name__ == "__main__":
    main()
