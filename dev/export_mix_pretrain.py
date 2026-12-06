"""产出「混合预训练模型」并留档，同时给出逐类微调结果（供挑样本）。

流程：
  1. 提取 ESC-50 50 类全量特征（缓存到 runs/feat_core50.npz，后续复用）
  2. 合成混合（2000 条，K∈1..3）并提特征（缓存到 runs/feat_core50_mix.npz）
  3. 留档：只用混合预训练的模型 → models/mix-pretrain-core50.pt
  4. 五折：混合预训练 → 单样本微调，统计单源逐类准确率（供找短板）
  5. 留档：全量微调后的模型 → models/m2s-core50-ft.pt

用法：python dev/export_mix_pretrain.py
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
MODELS = ROOT / "models"
SR = 8000
FIELD = 0.5
NF = 40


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


def save(model, mu, sd, classes, path: Path, meta: dict):
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"state_dict": model.state_dict(), "mu": mu, "sd": sd,
                "classes": classes, "config": {"n_frames": NF, "tau_m": 20.0,
                                               "field_gain": FIELD, "n_classes": len(classes)},
                "meta": meta}, path)
    print(f"  已存档 → {path} ({path.stat().st_size/1024:.0f} KB)")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mixes", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=1)
    args = ap.parse_args()

    import csv
    rows = list(csv.DictReader(open(ESC / "meta" / "esc50.csv", encoding="utf-8")))
    classes = sorted({r["category"] for r in rows})
    ci = {c: i for i, c in enumerate(classes)}
    by = defaultdict(list)
    for r in rows:
        by[r["category"]].append(ESC / "audio" / r["filename"])
    W, y = [], []
    for c in classes:
        for p in by[c]:
            W.append(load_wav(p))
            y.append(ci[c])
    y = np.array(y)
    nC = len(classes)
    Y1 = np.eye(nC, dtype=np.float32)[y]

    # ---- 特征（带缓存） ----
    cache = ROOT / "runs" / "feat_core50.npz"
    mixcache = ROOT / "runs" / "feat_core50_mix.npz"
    if cache.exists():
        F = np.load(cache)["F"]
        print(f"复用单标签特征缓存 {F.shape}")
    else:
        ns = load_snn(ESC)
        Net, temporal = ns["Net"], load_temporal(ESC)["temporal_feats"]
        net = make_class(Net)(n_frames=NF, tau_m=20.0, seed=args.seed)
        t0 = time.time()
        F = np.array([np.concatenate([net.run(w), temporal(w, n_frames=NF)]) for w in W])
        np.savez_compressed(cache, F=F)
        print(f"单标签特征 {F.shape} ({time.time()-t0:.0f}s) → 已缓存")

    if mixcache.exists():
        d = np.load(mixcache)
        F_mix, Y_mix = d["F"], d["Y"]
        print(f"复用混合特征缓存 {F_mix.shape}")
    else:
        ns = load_snn(ESC)
        Net, temporal = ns["Net"], load_temporal(ESC)["temporal_feats"]
        net = make_class(Net)(n_frames=NF, tau_m=20.0, seed=args.seed)
        rng = np.random.default_rng(0)
        pool = defaultdict(list)
        for wi, w in enumerate(W):
            pool[y[wi]].append(w)
        t0 = time.time()
        Mw, My = [], []
        for _ in range(args.mixes):
            K = int(rng.integers(1, 4))
            cs = rng.choice(nC, K, replace=False)
            Mw.append(mix([pool[c][rng.integers(len(pool[c]))] for c in cs]) if K > 1
                      else pool[cs[0]][rng.integers(len(pool[cs[0]]))])
            lab = np.zeros(nC, dtype=np.float32)
            lab[cs] = 1.0
            My.append(lab)
        F_mix = np.array([np.concatenate([net.run(w), temporal(w, n_frames=NF)]) for w in Mw])
        Y_mix = np.array(My)
        np.savez_compressed(mixcache, F=F_mix, Y=Y_mix)
        print(f"混合特征 {F_mix.shape} ({time.time()-t0:.0f}s) → 已缓存")

    # ---- 1) 留档：纯混合预训练模型 ----
    torch.manual_seed(1000)
    pre = nn.Linear(F.shape[1], nC)
    mu, sd = fit(pre, F_mix, Y_mix, 300, 1e-2)
    single_acc = float(np.mean(score(pre, mu, sd, F).argmax(1) == y))
    save(pre, mu, sd, classes, MODELS / "mix-pretrain-core50.pt",
         {"stage": "pretrain_mixtures_only", "train_mixes": args.mixes,
          "in_sample_single_acc": round(single_acc, 4), "vocab": "esc50-50"})
    print(f"  纯混合预训练：单源 in-sample 准确率 {single_acc:.3f}")

    # ---- 2) 五折：预训练→微调，逐类准确率 ----
    idx = np.random.default_rng(42).permutation(len(W))
    parts = np.array_split(idx, 5)
    per_class = np.zeros(nC)
    accs = []
    for f in range(5):
        tr, te = np.concatenate([parts[j] for j in range(5) if j != f]), parts[f]
        torch.manual_seed(1000)
        m = nn.Linear(F.shape[1], nC)
        fit(m, F_mix, Y_mix, 300, 1e-2)
        mu2, sd2 = fit(m, F[tr], Y1[tr], 100, 1e-3)
        pred = score(m, mu2, sd2, F[te]).argmax(1)
        accs.append(float(np.mean(pred == y[te])))
        for c in range(nC):
            msk = y[te] == c
            if msk.sum():
                per_class[c] += np.mean(pred[msk] == c) / 5
        print(f"  fold {f}: {accs[-1]:.3f}")

    order = np.argsort(per_class)
    worst = [{"class": classes[i], "acc": round(float(per_class[i]), 3)} for i in order[:10]]
    best = [{"class": classes[i], "acc": round(float(per_class[i]), 3)} for i in order[-5:]]

    # ---- 3) 留档：全量微调模型 ----
    torch.manual_seed(1000)
    final = nn.Linear(F.shape[1], nC)
    fit(final, F_mix, Y_mix, 300, 1e-2)
    mu3, sd3 = fit(final, F, Y1, 100, 1e-3)
    save(final, mu3, sd3, classes, MODELS / "m2s-core50-ft.pt",
         {"stage": "mixture_pretrain_then_single_finetune", "train_mixes": args.mixes,
          "cv_single_acc": round(float(np.mean(accs)), 4), "vocab": "esc50-50"})

    out = {"classes": classes, "n_classes": nC, "cv_single_acc": round(float(np.mean(accs)), 4),
           "cv_std": round(float(np.std(accs)), 4), "per_class": {classes[i]: round(float(per_class[i]), 3)
                                                                  for i in range(nC)},
           "worst10": worst, "best5": best}
    (ROOT / "runs" / "m2s_core50_perclass.json").write_text(
        json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")

    print(f"\n五折单源准确率 {np.mean(accs):.3f} ± {np.std(accs):.3f}")
    print("最差 10 类：" + ", ".join(f"{w['class']} {w['acc']:.2f}" for w in worst))
    print("最好 5 类：" + ", ".join(f"{b['class']} {b['acc']:.2f}" for b in best))
    print("\n→ models/mix-pretrain-core50.pt, models/m2s-core50-ft.pt, runs/m2s_core50_perclass.json")


if __name__ == "__main__":
    main()
