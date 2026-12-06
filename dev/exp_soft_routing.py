"""软路由（软分区的真·版本）：每个专家按「类型门控」加权，而不是硬分派。

流程：
  1. 每个片段算 6 个类型统计量，z-score 后做 k-means（k=5）得到 5 个类型中心
  2. 门控 g_t(x) = softmax(−‖x−c_t‖² / 2σ²)   （σ = 平均最近中心距离）
  3. 训练 5 个专家（同样输入），样本权重 = g_t(x)
  4. 输出 p(class) = Σ_t g_t(x) · p_t(class|x)
  对照：
    A 单模型（无门控）              —— 378+6 维 → MLP
    B 软路由 5 专家
    C 硬路由（argmax g）            —— 只用于对比「硬分派有多差」

评测：官方 5 折，单源 50 类。

用法：python dev/exp_soft_routing.py
"""
from __future__ import annotations

import json
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from scipy.cluster.vq import kmeans2

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "dev"))
from official_eval import load_esc, official_folds  # noqa: E402
from exp_verify_second_half import build_features  # noqa: E402
from exp_fullband import load_wav_sr  # noqa: E402
from exp_sound_type_features import type_stats  # noqa: E402

ESC = ROOT.parent / "audio-cnn" / "data" / "ESC-50-master"
K = 5
EPOCHS = 120


def mlp(n_in, n_out=50, hidden=256):
    return nn.Sequential(nn.Linear(n_in, hidden), nn.ReLU(), nn.Dropout(0.3),
                         nn.Linear(hidden, n_out))


def train(model, X, y, w=None, epochs=EPOCHS, lr=1e-3, seed=0):
    torch.manual_seed(seed)
    opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=1e-3)
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    lf = nn.CrossEntropyLoss(reduction="none")
    yt = torch.tensor(y)
    wt = None if w is None else torch.tensor(w, dtype=torch.float32)
    for ep in range(epochs):
        perm = torch.randperm(len(X))
        for i in range(0, len(perm), 128):
            ii = perm[i:i + 128]
            loss = lf(model(X[ii]), yt[ii])
            if wt is not None:
                loss = (loss * wt[ii]).mean() * len(ii) / (wt[ii].sum() + 1e-9)
            else:
                loss = loss.mean()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
        sch.step()
    return model


def main() -> None:
    classes, y, fold_of = load_esc()
    folds = official_folds(fold_of)
    nC = len(classes)
    PF = np.load(ROOT / "runs" / "feat_perframe.npy")
    ENV = np.load(ROOT / "runs" / "feat_frame_env12.npy")
    Xs = build_features(PF, ENV, 0, 40)

    import csv
    rows = list(csv.DictReader(open(ESC / "meta" / "esc50.csv", encoding="utf-8")))
    by = defaultdict(list)
    for r in rows:
        by[r["category"]].append(ESC / "audio" / r["filename"])
    paths = [p for c in classes for p in by[c]]
    W = [load_wav_sr(p, 8000) for p in paths]
    TS = np.array([type_stats(w) for w in W], dtype=np.float32)
    X_all = np.hstack([Xs, TS]).astype(np.float32)

    out = {}
    accs = {"A 单模型": [], "B 软路由": [], "C 硬路由": []}
    t0 = time.time()
    for f, (tr, te) in enumerate(folds):
        mu, sd = X_all[tr].mean(0), X_all[tr].std(0) + 1e-6
        A = torch.tensor((X_all[tr] - mu) / sd, dtype=torch.float32)
        B = torch.tensor((X_all[te] - mu) / sd, dtype=torch.float32)
        # 门控只在类型统计量（后 6 维）上算
        Ttr = ((X_all[tr] - mu) / sd)[:, -6:]
        Tte = ((X_all[te] - mu) / sd)[:, -6:]
        cent, _ = kmeans2(Ttr, K, minit="++", seed=1)
        d_tr = np.linalg.norm(Ttr[:, None, :] - cent[None], axis=2)
        d_te = np.linalg.norm(Tte[:, None, :] - cent[None], axis=2)
        sig = float(np.mean(np.sort(d_tr, 1)[:, 1:2])) + 1e-6
        g_tr = np.exp(-d_tr ** 2 / (2 * sig ** 2))
        g_tr = g_tr / (g_tr.sum(1, keepdims=True) + 1e-9)
        g_te = np.exp(-d_te ** 2 / (2 * sig ** 2))
        g_te = g_te / (g_te.sum(1, keepdims=True) + 1e-9)

        ytr = y[tr]
        # A 单模型
        m = train(mlp(A.shape[1]), A, ytr, w=None, seed=1000 + f)
        m.eval()
        with torch.no_grad():
            pa = torch.softmax(m(B), 1).numpy()
        accs["A 单模型"].append(float(np.mean(pa.argmax(1) == y[te])))

        # B 软路由
        experts = []
        for t in range(K):
            e = train(mlp(A.shape[1]), A, ytr, w=g_tr[:, t], seed=2000 + f * 10 + t)
            e.eval()
            experts.append(e)
        with torch.no_grad():
            pe = np.stack([torch.softmax(e(B), 1).numpy() for e in experts], 0)   # (K,N,C)
        pmix = (pe * g_te.T[:, :, None]).sum(0)
        accs["B 软路由"].append(float(np.mean(pmix.argmax(1) == y[te])))

        # C 硬路由
        hard = g_te.argmax(1)
        phard = pe[hard, np.arange(len(te))]
        accs["C 硬路由"].append(float(np.mean(phard.argmax(1) == y[te])))
        print(f"  fold {f+1}: A {accs['A 单模型'][-1]:.3f}  B {accs['B 软路由'][-1]:.3f}  "
              f"C {accs['C 硬路由'][-1]:.3f}  ({time.time()-t0:.0f}s)", flush=True)

    for k, v in accs.items():
        out[k] = {"acc": round(float(np.mean(v)), 4), "std": round(float(np.std(v)), 4)}
        print(f"{k:10s} {np.mean(v):.3f} ± {np.std(v):.3f}")
    (ROOT / "runs" / "soft_routing.json").write_text(
        json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print("\n→ runs/soft_routing.json")


if __name__ == "__main__":
    main()
