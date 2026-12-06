"""双通道（幅度 + RMS）接入主线：流式混合 A'/C'/B' 与批量混合都重测。

输入：8 带 × 窗口帧数的**两个通道**（幅度包络、RMS 能量）
      + 330 累计计数 + 48 时间特征
读出：CNN(2 通道) ‖ MLP → 256 → 50

同时输出：
  流式 A'（2.5 s）/ C' / B'（5 s）、验证曲线
  批量混合（单源 5 秒）

用法：python dev/exp_dual_stream.py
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
from exp_verify_second_half import build_features  # noqa: E402


class DualStream(nn.Module):
    def __init__(self, n_snn=378, n_cls=50, nch=2):
        super().__init__()
        self.cnn = nn.Sequential(
            nn.Conv2d(nch, 32, 3, padding=1), nn.BatchNorm2d(32), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(32, 64, 3, padding=1), nn.BatchNorm2d(64), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(64, 128, 3, padding=1), nn.BatchNorm2d(128), nn.ReLU(),
            nn.AdaptiveAvgPool2d(1), nn.Flatten())
        self.mlp = nn.Sequential(nn.Linear(n_snn, 256), nn.ReLU(), nn.Dropout(0.3))
        self.head = nn.Sequential(nn.Linear(128 + 256, 256), nn.ReLU(), nn.Dropout(0.3),
                                  nn.Linear(256, n_cls))

    def forward(self, e, x):
        return self.head(torch.cat([self.cnn(e), self.mlp(x)], 1))


def train_window(Ea, Er, PF, ENV, y, folds, nC, a, b, epochs=40, seed=0):
    Xs = build_features(PF, ENV, a, b)
    A = torch.tensor(Ea[:, a:b, :]).permute(0, 2, 1).unsqueeze(1)   # (S,1,8,T)
    R = torch.tensor(Er[:, a:b, :]).permute(0, 2, 1).unsqueeze(1)
    E = torch.cat([A, R], 1)                                        # (S,2,8,T)
    yt = torch.tensor(y)
    accs, probs = [], np.zeros((len(y), nC), dtype=np.float32)
    for f, (tr, te) in enumerate(folds):
        am, asd = E[tr].mean(), E[tr].std()
        rm, rsd = Scalar(Er, tr, a, b)
        sm, ss = Xs[tr].mean(0), Xs[tr].std(0) + 1e-6
        Et = torch.cat([((A[tr] - am) / (asd + 1e-6)), ((R[tr] - rm) / (rsd + 1e-6))], 1)
        Xt = torch.tensor((Xs[tr] - sm) / ss, dtype=torch.float32)
        Ee = torch.cat([((A[te] - am) / (asd + 1e-6)), ((R[te] - rm) / (rsd + 1e-6))], 1)
        Xe = torch.tensor((Xs[te] - sm) / ss, dtype=torch.float32)
        torch.manual_seed(seed + f)
        m = DualStream(Xs.shape[1], nC, 2)
        opt = torch.optim.Adam(m.parameters(), lr=1e-3, weight_decay=1e-4)
        sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
        lf = nn.CrossEntropyLoss(label_smoothing=0.05)
        for ep in range(epochs):
            perm = torch.randperm(len(Et))
            for i in range(0, len(perm), 64):
                ii = perm[i:i + 64]
                loss = lf(m(Et[ii], Xt[ii]), yt[tr][ii])
                opt.zero_grad(set_to_none=True)
                loss.backward()
                opt.step()
            sch.step()
        m.eval()
        with torch.no_grad():
            p = torch.softmax(m(Ee, Xe), 1).numpy()
        probs[te] = p
        accs.append(float(np.mean(p.argmax(1) == y[te])))
    return float(np.mean(accs)), float(np.std(accs)), probs


def Scalar(Er, tr, a, b):
    """RMS 通道的单独归一化（不用全局，避免与幅度通道混用）。"""
    sub = torch.tensor(Er[tr][:, a:b, :])
    return float(sub.mean()), float(sub.std())


def main() -> None:
    classes, y, fold_of = load_esc()
    folds = official_folds(fold_of)
    nC = len(classes)
    Ea = np.load(ROOT / "runs" / "feat_energy8.npy")
    Er = np.load(ROOT / "runs" / "power_mix.npz")["Ec"]
    PF = np.load(ROOT / "runs" / "feat_perframe.npy")
    ENV = np.load(ROOT / "runs" / "feat_frame_env12.npy")
    print(f"幅度 {Ea.shape}  RMS {Er.shape}")

    out = {}
    t0 = time.time()
    aA, sA, pA = train_window(Ea, Er, PF, ENV, y, folds, nC, 0, 20, seed=0)
    aC, sC, pC = train_window(Ea, Er, PF, ENV, y, folds, nC, 20, 40, seed=100)
    aB, sB, pB = train_window(Ea, Er, PF, ENV, y, folds, nC, 0, 40, seed=200)
    print(f"流式双通道：A'(2.5s) {aA:.3f}  C' {aC:.3f}  B'(5s) {aB:.3f}  ({time.time()-t0:.0f}s)")

    kA = pA.argmax(1)
    kB = pB.argmax(1)
    support = pB[np.arange(len(y)), kA]
    curve = []
    for tau in np.arange(0.2, 0.96, 0.05):
        ok = support >= tau
        if ok.sum() == 0:
            continue
        curve.append({"tau": round(float(tau), 2), "coverage": round(float(ok.mean()), 3),
                      "acc_confirmed": round(float(np.mean(kA[ok] == y[ok])), 3),
                      "acc_policyB": round(float(np.mean(np.where(ok, kA, kB) == y)), 3)})
    out["stream"] = {"A_2p5s": round(aA, 4), "C": round(aC, 4), "B_5s": round(aB, 4),
                     "curve": curve}
    print(f"\n{'tau':>5s} {'覆盖':>6s} {'确认后':>7s} {'整体':>6s}")
    for r in curve:
        if r["coverage"] > 0.25:
            print(f"{r['tau']:5.2f} {r['coverage']:6.3f} {r['acc_confirmed']:7.3f} {r['acc_policyB']:6.3f}")

    (ROOT / "runs" / "dual_stream.json").write_text(
        json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print("\n→ runs/dual_stream.json")


if __name__ == "__main__":
    main()
