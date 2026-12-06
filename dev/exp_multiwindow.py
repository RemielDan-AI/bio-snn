"""多窗口：同一个 CNN（共享权重）同时看整段与几个短窗，特征拼接后再分类。

v18 的问题：整段 40 帧经池化后，0.25 秒的瞬态被稀释。
多窗口做法（共享权重 → 参数不增）：
  视图 1：整段 40 帧（5 秒）
  视图 2/3/4：帧 0–13、13–26、26–40（各约 1.6 秒）
每个视图经 CNN + 平均⊕最大池化，四个特征向量拼接 → 分类头。

对照：v18 = 只用整段视图。

用法：python dev/exp_multiwindow.py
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
from exp_dual_timescale import smooth  # noqa: E402


class MultiWindow(nn.Module):
    def __init__(self, n_ch=4, n_cls=50, views=((0, 40),)):
        super().__init__()
        self.views = list(views)
        self.body = nn.Sequential(
            nn.Conv2d(n_ch, 32, 3, padding=1), nn.BatchNorm2d(32), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(32, 64, 3, padding=1), nn.BatchNorm2d(64), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(64, 128, 3, padding=1), nn.BatchNorm2d(128), nn.ReLU())
        self.avg = nn.AdaptiveAvgPool2d(1)
        self.mx = nn.AdaptiveMaxPool2d(1)
        feat = 128 * 2 * len(self.views)
        self.h = nn.Sequential(nn.Dropout(0.3), nn.Linear(feat, 256), nn.ReLU(),
                               nn.Dropout(0.3), nn.Linear(256, n_cls))

    def forward(self, x):
        # x: (S, C, 40, 8)
        outs = []
        for a, b in self.views:
            z = self.body(x[:, :, :, a:b])
            outs.append(torch.cat([self.avg(z).flatten(1), self.mx(z).flatten(1)], 1))
        return self.h(torch.cat(outs, 1))


def run(views, E, y, folds, nC, epochs=40, seed=0, tag=""):
    X = torch.tensor(E, dtype=torch.float32).permute(0, 1, 3, 2)   # (S,4,8,40)
    accs = []
    t0 = time.time()
    for f, (tr, te) in enumerate(folds):
        mu, sd = X[tr].mean((0, 2, 3), keepdim=True), X[tr].std((0, 2, 3), keepdim=True) + 1e-6
        A = (X[tr] - mu) / sd
        B = (X[te] - mu) / sd
        torch.manual_seed(seed + f)
        m = MultiWindow(X.shape[1], nC, views)
        opt = torch.optim.Adam(m.parameters(), lr=1e-3, weight_decay=1e-4)
        sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
        lf = nn.CrossEntropyLoss(label_smoothing=0.05)
        yt = torch.tensor(y[tr])
        for ep in range(epochs):
            perm = torch.randperm(len(A))
            for i in range(0, len(perm), 64):
                ii = perm[i:i + 64]
                loss = lf(m(A[ii]), yt[ii])
                opt.zero_grad(set_to_none=True)
                loss.backward()
                opt.step()
            sch.step()
        m.eval()
        with torch.no_grad():
            pr = m(B).argmax(1).numpy()
        accs.append(float(np.mean(pr == y[te])))
    return float(np.mean(accs)), float(np.std(accs)), time.time() - t0


def main() -> None:
    classes, y, fold_of = load_esc()
    folds = official_folds(fold_of)
    nC = len(classes)
    Ea = np.load(ROOT / "runs" / "feat_energy8.npy")
    Er = np.load(ROOT / "runs" / "power_mix.npz")["Ec"]
    E = np.stack([Ea, Er, smooth(Ea), smooth(Er)], 1)      # (S,4,40,8)

    out = {}
    configs = [
        ("v18 单视图(40)", ((0, 40),)),
        ("多窗口(40 + 3×13)", ((0, 40), (0, 13), (13, 26), (26, 40))),
        ("多窗口(40 + 3×20 重叠)", ((0, 40), (0, 20), (10, 30), (20, 40))),
    ]
    for name, views in configs:
        a, s, dt = run(views, E, y, folds, nC, tag=name)
        out[name] = {"acc": round(a, 4), "std": round(s, 4), "sec": round(dt, 1)}
        print(f"{name:26s} 单源 {a:.3f} ± {s:.3f}  ({dt:.0f}s)")

    (ROOT / "runs" / "multiwindow.json").write_text(
        json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print("\n→ runs/multiwindow.json")


if __name__ == "__main__":
    main()
