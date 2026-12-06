"""全量 19,413 条 + 类别均衡：能不能超过只 ESC 的 0.389？

协议（与 finetune_with_extras 一致，保证可比）：
  5 折（按 ESC 2000 条切）
  训练 = ESC 训练折 + 全部额外数据（US8K 8732 + FSD 7241 + 真实 1440）
  测试 = ESC 留出折
  采样：按类频次反比加权（57 类等权）

另外报告各来源的 in-sample 准确率，用来看「更多数据有没有覆盖到」。

用法：python dev/train_all_balanced.py
"""
from __future__ import annotations

import json
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

ROOT = Path(__file__).resolve().parent.parent
CACHE = ROOT / "runs" / "feat_all"


def load_all(classes: list[str]):
    ci = {c: i for i, c in enumerate(classes)}
    esc = (np.load(CACHE / "esc_F.npy"), np.load(CACHE / "esc_y.npy"))
    us = (np.load(CACHE / "us8k_F.npy"), np.load(CACHE / "us8k_y.npy"))
    fsd = (np.load(CACHE / "fsd_F.npy"), np.load(CACHE / "fsd_y.npy"))
    real = (np.load(CACHE / "real_F.npy"), np.load(CACHE / "real_y.npy"))
    return esc, us, fsd, real


def main() -> None:
    vocab = json.loads((ROOT / "runs" / "vocab.json").read_text(encoding="utf-8"))
    classes = vocab["classes"]
    nC = len(classes)

    esc, us, fsd, real = load_all(classes)
    X_esc, y_esc = esc
    X_extra = np.vstack([us[0], fsd[0], real[0]])
    y_extra = np.concatenate([us[1], fsd[1], real[1]])
    print(f"ESC {X_esc.shape}  额外 {X_extra.shape}  类别 {nC}")

    Y_extra = np.zeros((len(y_extra), nC), dtype=np.float32)
    Y_extra[np.arange(len(y_extra)), y_extra] = 1.0
    Y_esc = np.zeros((len(y_esc), nC), dtype=np.float32)
    Y_esc[np.arange(len(y_esc)), y_esc] = 1.0

    idx = np.random.default_rng(42).permutation(len(y_esc))
    parts = np.array_split(idx, 5)

    t0 = time.time()
    accs, per = [], np.zeros(nC)
    for f in range(5):
        np.random.seed(1000 + f)
        torch.manual_seed(1000 + f)
        tr, te = np.concatenate([parts[j] for j in range(5) if j != f]), parts[f]
        X = np.vstack([X_esc[tr], X_extra])
        Y = np.vstack([Y_esc[tr], Y_extra])

        mu, sd = X_esc[tr].mean(0), X_esc[tr].std(0) + 1e-6
        A = torch.tensor((X - mu) / sd, dtype=torch.float32)
        yt = torch.tensor(Y)
        lab = Y.argmax(1)
        cnt = np.bincount(lab, minlength=nC).astype(np.float64)
        w = 1.0 / np.maximum(cnt[lab], 1)
        w = w / w.sum()

        model = nn.Linear(X.shape[1], nC)
        opt = torch.optim.Adam(model.parameters(), lr=5e-4, weight_decay=1e-3)
        lossf = nn.BCEWithLogitsLoss()
        for ep in range(60):
            perm = torch.from_numpy(np.random.choice(len(A), size=len(A), replace=True, p=w))
            for i in range(0, len(perm), 256):
                ii = perm[i:i + 256]
                loss = lossf(model(A[ii]), yt[ii])
                opt.zero_grad(set_to_none=True)
                loss.backward()
                opt.step()
        model.eval()
        with torch.no_grad():
            pr = model(torch.tensor((X_esc[te] - mu) / sd,
                                    dtype=torch.float32)).argmax(1).numpy()
        accs.append(float(np.mean(pr == y_esc[te])))
        for c in range(nC):
            msk = y_esc[te] == c
            if msk.sum():
                per[c] += np.mean(pr[msk] == c) / 5
        print(f"  fold {f}: {accs[-1]:.3f} ({time.time()-t0:.0f}s)")

    print(f"\n全量+均衡 ESC 五折：{np.mean(accs):.3f} ± {np.std(accs):.3f}"
          f"   （只 ESC 基线 0.379 / 预训练+微调 0.389）")

    esc_classes = [classes[i] for i in range(nC) if per[i] > 0]
    worst = sorted(((classes[i], per[i]) for i in range(nC) if per[i] > 0), key=lambda kv: kv[1])[:10]
    best = sorted(((classes[i], per[i]) for i in range(nC) if per[i] > 0), key=lambda kv: -kv[1])[:8]
    print("最差 10 类：" + ", ".join(f"{c} {v:.2f}" for c, v in worst))
    print("最好 8 类：" + ", ".join(f"{c} {v:.2f}" for c, v in best))

    # 最终模型：全部数据 + 均衡
    np.random.seed(2000)
    torch.manual_seed(2000)
    X = np.vstack([X_esc, X_extra])
    Y = np.vstack([Y_esc, Y_extra])
    mu, sd = X_esc.mean(0), X_esc.std(0) + 1e-6
    A = torch.tensor((X - mu) / sd, dtype=torch.float32)
    yt = torch.tensor(Y)
    lab = Y.argmax(1)
    cnt = np.bincount(lab, minlength=nC).astype(np.float64)
    w = 1.0 / np.maximum(cnt[lab], 1)
    w = w / w.sum()
    model = nn.Linear(X.shape[1], nC)
    opt = torch.optim.Adam(model.parameters(), lr=5e-4, weight_decay=1e-3)
    lossf = nn.BCEWithLogitsLoss()
    for ep in range(60):
        perm = torch.from_numpy(np.random.choice(len(A), size=len(A), replace=True, p=w))
        for i in range(0, len(perm), 256):
            ii = perm[i:i + 256]
            loss = lossf(model(A[ii]), yt[ii])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()

    out = ROOT / "models" / "all-data-balanced.pt"
    torch.save({"state_dict": model.state_dict(), "mu": mu, "sd": sd, "classes": classes,
                "config": {"n_frames": 40, "tau_m": 20.0, "field_gain": 0.5},
                "meta": {"stage": "all_data_balanced", "n_train": int(len(X)),
                         "cv_esc": round(float(np.mean(accs)), 4)}}, out)
    print(f"已存档 → {out}")

    (ROOT / "runs" / "all_data_balanced.json").write_text(json.dumps({
        "cv_esc": round(float(np.mean(accs)), 4), "cv_std": round(float(np.std(accs)), 4),
        "n_train": int(len(X)), "n_classes": nC,
        "per_class": {classes[i]: round(float(per[i]), 3) for i in range(nC) if per[i] > 0},
    }, ensure_ascii=False, indent=2), encoding="utf-8")
    print("→ runs/all_data_balanced.json")


if __name__ == "__main__":
    main()
