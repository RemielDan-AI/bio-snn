"""50 类核心版：混合预训练 → 单样本微调（M→S）的完整跑通与基线数字。

词表 = ESC-50 全部 50 类（每类 40 条，共 2000）。
训练/评估：
  混合预训练：用训练折的片段合成 K∈1..3 的混合（50 维多热标签），800 条/折
  单样本微调：训练折的 50 类单标签样本
  测试：
    单源：留出折 400 条（50 类 top-1 准确率）
    混合：留出折合成 2 源 100 条 + 3 源 50 条，用 rel0.6 决策

对比 S_only（只单标签）、M_only（只混合）、M2S（混合→单样本微调）。

用法：python dev/exp_m2s_core50.py
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from collections import defaultdict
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
FIELD = 0.5


def load_wav(p: Path) -> np.ndarray:
    fs, x = wavfile.read(p)
    x = x.astype(np.float32)
    if x.ndim > 1:
        x = x.mean(1)
    if fs != SR:
        g = np.gcd(SR, fs)
        x = resample_poly(x, SR // g, fs // g)
    return x / (np.abs(x).max() + 1e-9)


def mix(wavs):
    n = max(len(w) for w in wavs)
    out = np.zeros(n, dtype=np.float32)
    for w in wavs:
        w = w[:n]
        out[: len(w)] += w / (np.sqrt(np.mean(w ** 2)) + 1e-9)
    return out / (np.abs(out).max() + 1e-9)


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


def fit(model, F, Y, epochs, lr):
    mu, sd = F.mean(0), F.std(0) + 1e-6
    A = torch.tensor((F - mu) / sd, dtype=torch.float32)
    yt = torch.tensor(Y, dtype=torch.float32)
    opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=1e-3)
    lossf = nn.BCEWithLogitsLoss()
    for _ in range(epochs):
        perm = torch.randperm(len(A))
        for i in range(0, len(perm), 128):
            ii = perm[i:i + 128]
            loss = lossf(model(A[ii]), yt[ii])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
    return mu, sd


def score(model, mu, sd, F):
    model.eval()
    with torch.no_grad():
        return torch.sigmoid(model(torch.tensor((F - mu) / sd, dtype=torch.float32))).numpy()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--fold-mixes", type=int, default=800, dest="fold_mixes")
    ap.add_argument("--seed", type=int, default=1)
    args = ap.parse_args()

    import csv
    rows = list(csv.DictReader(open(ESC / "meta" / "esc50.csv", encoding="utf-8")))
    classes = sorted({r["category"] for r in rows})
    cls_idx = {c: i for i, c in enumerate(classes)}
    by = defaultdict(list)
    for r in rows:
        by[r["category"]].append(ESC / "audio" / r["filename"])
    W, y = [], []
    for c in classes:
        for p in by[c]:
            W.append(load_wav(p))
            y.append(cls_idx[c])
    y = np.array(y)
    nC = len(classes)
    print(f"{nC} 类 / {len(W)} 条")

    ns = load_snn(ESC)
    Net, temporal = ns["Net"], load_temporal(ESC)["temporal_feats"]
    net = make_class(Net)(n_frames=40, tau_m=20.0, seed=args.seed)

    def feats(w):
        return np.concatenate([net.run(w), temporal(w, n_frames=40)])

    t0 = time.time()
    F_esc = np.array([feats(w) for w in W])
    print(f"单标签特征完成 {F_esc.shape} ({time.time()-t0:.0f}s)")

    idx = np.random.default_rng(42).permutation(len(W))
    parts = np.array_split(idx, 5)
    rng = np.random.default_rng(0)
    Y1 = np.eye(nC, dtype=np.float32)[y]

    configs = ("S_only", "M_only", "M2S")
    res = {c: defaultdict(list) for c in configs}

    for f in range(5):
        tr, te = np.concatenate([parts[j] for j in range(5) if j != f]), parts[f]
        pool = defaultdict(list)
        for i in tr:
            pool[y[i]].append(W[i])

        # 合成预训练混合
        trM, trY = [], []
        for _ in range(args.fold_mixes):
            K = int(rng.integers(1, 4))
            cs = rng.choice(nC, K, replace=False)
            trM.append(mix([pool[c][rng.integers(len(pool[c]))] for c in cs]) if K > 1
                       else pool[cs[0]][rng.integers(len(pool[cs[0]]))])
            lab = np.zeros(nC, dtype=np.float32)
            lab[cs] = 1.0
            trY.append(lab)
        F_syn = np.array([feats(w) for w in trM])
        Y_syn = np.array(trY)

        # 测试混合
        te_pool = defaultdict(list)
        for i in te:
            te_pool[y[i]].append(W[i])
        Mw, Tm, Ks = [], [], []
        for K, n_mix in ((2, 100), (3, 50)):
            for _ in range(n_mix):
                cs = rng.choice(nC, K, replace=False)
                Mw.append(mix([te_pool[c][rng.integers(len(te_pool[c]))] for c in cs]))
                lab = np.zeros(nC, dtype=bool)
                lab[cs] = True
                Tm.append(lab)
                Ks.append(K)
        F_te = np.array([feats(w) for w in Mw])
        Tm, Ks = np.array(Tm), np.array(Ks)

        for cfg in configs:
            torch.manual_seed(1000)
            model = nn.Linear(F_esc.shape[1], nC)
            if cfg == "S_only":
                mu, sd = fit(model, F_esc[tr], Y1[tr], 300, 1e-2)
            elif cfg == "M_only":
                mu, sd = fit(model, F_syn, Y_syn, 300, 1e-2)
            else:
                fit(model, F_syn, Y_syn, 300, 1e-2)
                mu, sd = fit(model, F_esc[tr], Y1[tr], 100, 1e-3)

            single = float(np.mean(score(model, mu, sd, F_esc[te]).argmax(1) == y[te]))
            S = score(model, mu, sd, F_te)
            P = S >= 0.6 * S.max(1, keepdims=True)
            exact = float(np.mean([np.array_equal(p, t) for p, t in zip(P, Tm)]))
            at1 = float(np.mean([(p & t).any() for p, t in zip(P, Tm)]))
            tp = (P & Tm).sum()
            fp = (P & ~Tm).sum()
            fn = (~P & Tm).sum()
            f1 = float(2 * tp / max(2 * tp + fp + fn, 1))
            k2 = float(np.mean([np.array_equal(p, t) for p, t in zip(P[Ks == 2], Tm[Ks == 2])]))
            k3 = float(np.mean([np.array_equal(p, t) for p, t in zip(P[Ks == 3], Tm[Ks == 3])]))
            res[cfg]["m"].append((single, exact, at1, f1, k2, k3))
        print(f"  fold {f} ({time.time()-t0:.0f}s)")

    out = {}
    print(f"\n{'配置':8s} {'单源50类':>9s} {'混合全对':>8s} {'至少一个':>8s} "
          f"{'F1':>6s} {'双源':>6s} {'三源':>6s}")
    for cfg in configs:
        m = np.array(res[cfg]["m"]).mean(0)
        out[cfg] = {"single_acc": round(float(m[0]), 4), "mix_exact": round(float(m[1]), 4),
                    "mix_at_least_one": round(float(m[2]), 4), "mix_f1": round(float(m[3]), 4),
                    "mix_k2": round(float(m[4]), 4), "mix_k3": round(float(m[5]), 4)}
        print(f"{cfg:8s} {m[0]:9.3f} {m[1]:8.3f} {m[2]:8.3f} {m[3]:6.3f} "
              f"{m[4]:6.3f} {m[5]:6.3f}")

    out["classes"] = classes
    out["n_classes"] = nC
    (ROOT / "runs" / "m2s_core50.json").write_text(
        json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print("\n→ runs/m2s_core50.json")


if __name__ == "__main__":
    main()
