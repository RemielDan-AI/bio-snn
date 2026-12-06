"""音频级数据增强：在「当前最优配置」下测，看数据量是不是真正的瓶颈。

每个样本生成 3 个增强版本（特征层面同构，标签不变）：
  shift  随机平移 ±0.5 s（循环）
  gain   ×0.5 / ×2.0（改变响度）
  noise  加 −25 dB 白噪
评估严格按原始样本分折：训练用「训练折的原始 + 其增强」，测试只用「测试折的原始」，
避免同一原始样本的增强副本泄漏到测试折。

对照：只用原始（0.569 基线）vs 原始 + 增强。

用法：python dev/exp_aug_audio.py
"""
from __future__ import annotations

import json
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "dev"))
from run_eval import load_temporal  # noqa: E402
from exp_fast_stdp import load_wav, NF  # noqa: E402
from exp_signed_ei import NetSigned, mlp_cv  # noqa: E402

ESC = ROOT.parent / "audio-cnn" / "data" / "ESC-50-master"
N, L = 330, (330 / 1200.0) ** (1 / 3)
SR = 8000


def augs(x, rng):
    out = []
    sh = int(rng.integers(-SR // 2, SR // 2))
    out.append(np.roll(x, sh))
    out.append(x * float(rng.choice([0.5, 2.0])))
    noise = rng.normal(0, 0.03, size=len(x)).astype(np.float32)
    out.append(x + noise)
    return out


def main() -> None:
    import csv
    import torch
    import torch.nn as nn
    rows = list(csv.DictReader(open(ESC / "meta" / "esc50.csv", encoding="utf-8")))
    classes = sorted({r["category"] for r in rows})
    ci = {c: i for i, c in enumerate(classes)}
    nC = len(classes)
    by = defaultdict(list)
    for r in rows:
        by[r["category"]].append(ESC / "audio" / r["filename"])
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

    cache = ROOT / "runs" / "feat_aug.npz"
    if cache.exists():
        d = np.load(cache)
        X0, XA = d["X0"], d["XA"]
        print(f"复用缓存 clean {X0.shape} aug {XA.shape}")
    else:
        net = NetSigned(n=N, n_ch=12, L=L, p_inh=0.2)
        rng = np.random.default_rng(7)
        t0 = time.time()
        X0, XA = [], []
        for w_ in W:
            c0 = net.run(w_)
            X0.append(np.concatenate([c0, temporal(w_, n_frames=NF)]))
            for wa in augs(w_, rng):
                ca = net.run(wa)
                XA.append(np.concatenate([ca, temporal(wa, n_frames=NF)]))
        X0 = np.array(X0, dtype=np.float32)
        XA = np.array(XA, dtype=np.float32).reshape(len(W), 3, -1)
        np.savez_compressed(cache, X0=X0, XA=XA)
        print(f"特征完成 {X0.shape} / {XA.shape} ({time.time()-t0:.0f}s)")

    def train_eval(use_aug: bool):
        accs = []
        for f, (tr, te) in enumerate(folds):
            Xtr = X0[tr]
            ytr = y[tr]
            if use_aug:
                Xtr = np.vstack([Xtr, XA[tr].reshape(-1, XA.shape[2])])
                ytr = np.concatenate([ytr, np.repeat(y[tr], 3)])
            torch.manual_seed(1000 + f)
            mu, sd = Xtr.mean(0), Xtr.std(0) + 1e-6
            A = torch.tensor((Xtr - mu) / sd, dtype=torch.float32)
            yt = torch.tensor(ytr)
            B = torch.tensor((X0[te] - mu) / sd, dtype=torch.float32)
            m = nn.Sequential(nn.Linear(A.shape[1], 512), nn.ReLU(), nn.Dropout(0.3),
                              nn.Linear(512, nC))
            opt = torch.optim.Adam(m.parameters(), lr=1e-3, weight_decay=1e-3)
            sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=200)
            lf = nn.CrossEntropyLoss()
            for ep in range(200):
                perm = torch.randperm(len(A))
                for i in range(0, len(perm), 128):
                    ii = perm[i:i + 128]
                    loss = lf(m(A[ii]), yt[ii])
                    opt.zero_grad(set_to_none=True)
                    loss.backward()
                    opt.step()
                sch.step()
            m.eval()
            with torch.no_grad():
                pr = m(B).argmax(1).numpy()
            accs.append(float(np.mean(pr == y[te])))
        return float(np.mean(accs)), float(np.std(accs))

    out = {}
    for name, flag in (("clean only", False), ("clean + 3 aug", True)):
        a, s = train_eval(flag)
        out[name] = {"acc": round(a, 4), "std": round(s, 4)}
        print(f"{name:14s} {a:.3f} ± {s:.3f}")

    (ROOT / "runs" / "aug_audio.json").write_text(
        json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print("\n→ runs/aug_audio.json")


if __name__ == "__main__":
    main()
