"""在「当前最优配置 + 官方折」下测混合样本能力。

之前的混合实验是旧配置（N=1200、随机折），数字不能直接搬。
这里用同一套网络/特征/读出，只换测试输入：
  单源测试：ESC 官方测试折的 400 条干净片段（= 0.505）
  混合测试：从测试折随机取 2 个不同类的片段，按等 RMS 相加（K=2）

指标：
  top1 命中    预测第一名是两源之一的概率
  top2 全中    两源都进前二
  top2 至少一个 前二中包含任一源
  top3 至少一个
对照随机基线：两源之一进 top1 = 2/50 = 0.04，进 top2 ≈ 0.078，进 top3 ≈ 0.115

用法：python dev/exp_mixture_official.py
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
from official_eval import load_esc, official_folds  # noqa: E402
from run_eval import load_temporal  # noqa: E402
from exp_fast_stdp import FastSTDPNet, load_wav, NF  # noqa: E402
from exp_stdp_window import run as run_stdp  # noqa: E402

ESC = ROOT.parent / "audio-cnn" / "data" / "ESC-50-master"
N, L = 330, (330 / 1200.0) ** (1 / 3)
DG, SG, AP, AM = 2.0, 1.0, 0.4, 0.2


def train_mlp(X, y, nC, epochs=150, seed=1000):
    torch.manual_seed(seed)
    mu, sd = X.mean(0), X.std(0) + 1e-6
    A = torch.tensor((X - mu) / sd, dtype=torch.float32)
    yt = torch.tensor(y)
    m = nn.Sequential(nn.Linear(A.shape[1], 512), nn.ReLU(), nn.Dropout(0.3),
                      nn.Linear(512, nC))
    opt = torch.optim.Adam(m.parameters(), lr=1e-3, weight_decay=1e-3)
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    lf = nn.CrossEntropyLoss()
    for ep in range(epochs):
        perm = torch.randperm(len(A))
        for i in range(0, len(perm), 128):
            ii = perm[i:i + 128]
            loss = lf(m(A[ii]), yt[ii])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
        sch.step()
    m.eval()
    return m, mu, sd


def main() -> None:
    classes, y, fold_of = load_esc(ESC / "meta" / "esc50.csv")
    folds = official_folds(fold_of)
    nC = len(classes)
    d = np.load(ROOT / "runs" / "feat_best330.npz")
    X, yc = d["X"], d["y"]
    assert (yc == y).all()

    import csv
    rows = list(csv.DictReader(open(ESC / "meta" / "esc50.csv", encoding="utf-8")))
    by = {}
    for r in rows:
        by.setdefault(r["category"], []).append(ESC / "audio" / r["filename"])
    paths = [p for c in classes for p in by[c]]
    W = [load_wav(p) for p in paths]
    temporal = load_temporal(ESC)["temporal_feats"]
    net = FastSTDPNet(n=N, L=L, a_plus=AP)

    rng = np.random.default_rng(11)
    res = {"single": [], "top1": [], "top2_both": [], "top2_any": [], "top3_any": []}
    t0 = time.time()
    for f, (tr, te) in enumerate(folds):
        m, mu, sd = train_mlp(X[tr], y[tr], nC, seed=1000 + f)
        # 单源基线
        with torch.no_grad():
            pr = m(torch.tensor((X[te] - mu) / sd, dtype=torch.float32)).numpy()
        res["single"].append(float(np.mean(pr.argmax(1) == y[te])))

        # 构造 K=2 混合：每折取测试折的一半做配对（200 对）
        order = rng.permutation(len(te))
        pairs = []
        for a in range(0, len(order) - 1, 2):
            i, j = te[order[a]], te[order[a + 1]]
            if y[i] != y[j]:
                pairs.append((i, j))
        Xm = []
        for i, j in pairs:
            wi, wj = W[i], W[j]
            n = min(len(wi), len(wj))
            x = wi[:n] / (np.sqrt((wi[:n] ** 2).mean()) + 1e-9) + \
                wj[:n] / (np.sqrt((wj[:n] ** 2).mean()) + 1e-9)
            c = run_stdp(net, x, DG, SG, AP, AM)[0]
            Xm.append(np.concatenate([c, temporal(x, n_frames=NF)]))
        Xm = np.array(Xm, dtype=np.float32)
        with torch.no_grad():
            pm = m(torch.tensor((Xm - mu) / sd, dtype=torch.float32)).numpy()
        top = np.argsort(-pm, axis=1)
        t1 = top[:, 0]
        t2 = top[:, :2]
        t3 = top[:, :3]
        src = np.array([[y[i], y[j]] for i, j in pairs])
        res["top1"].append(float(np.mean([t1[k] in src[k] for k in range(len(pairs))])))
        res["top2_both"].append(float(np.mean([set(t2[k]) == set(src[k]) for k in range(len(pairs))])))
        res["top2_any"].append(float(np.mean([len(set(t2[k]) & set(src[k])) >= 1 for k in range(len(pairs))])))
        res["top3_any"].append(float(np.mean([len(set(t3[k]) & set(src[k])) >= 1 for k in range(len(pairs))])))
        print(f"fold {f+1}: 单源 {res['single'][-1]:.3f}  混合 {len(pairs)} 对 → "
              f"top1命中 {res['top1'][-1]:.3f}  top2全中 {res['top2_both'][-1]:.3f}  "
              f"top2至少一个 {res['top2_any'][-1]:.3f}  ({time.time()-t0:.0f}s)")

    out = {k: round(float(np.mean(v)), 4) for k, v in res.items()}
    out["n_pairs_per_fold"] = int(np.mean([len(te) // 2 for _, te in folds]))
    print("\n平均：", json.dumps(out, ensure_ascii=False))
    (ROOT / "runs" / "mixture_official.json").write_text(
        json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print("→ runs/mixture_official.json")


if __name__ == "__main__":
    main()
