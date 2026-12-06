"""把「流式 + 后段验证」固化为默认（v15），并训练可部署的三个模型。

模型：
  A  前 2.5 秒（帧 0–19）      → 第一印象（2.5 秒时就能出）
  C  后 2.5 秒（帧 20–39）     → 独立验证证据
  B  完整 5 秒（帧 0–39）      → 全量判决

决策：
  2.5 秒：先给 A（第一印象）
  5.0 秒：若 A 与 C 一致 → 确认（官方 5 折下准确率 0.657）
          若不一致     → 用 B 的判决，并标记为「未确认」（0.407）

产出：models/stream-v15.pt（三组权重 + 配置 + 成绩）

用法：python dev/archive_stream_v15.py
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
from exp_verify_second_half import build_features, train_predict  # noqa: E402

ESC = ROOT.parent / "audio-cnn" / "data" / "ESC-50-master"


def fit_all(X, y, nC, epochs=150, hidden=256, seed=0):
    torch.manual_seed(seed)
    mu, sd = X.mean(0), X.std(0) + 1e-6
    A = torch.tensor((X - mu) / sd, dtype=torch.float32)
    yt = torch.tensor(y)
    m = nn.Sequential(nn.Linear(A.shape[1], hidden), nn.ReLU(), nn.Dropout(0.3),
                      nn.Linear(hidden, nC))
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
    PF = np.load(ROOT / "runs" / "feat_perframe.npy")
    ENV = np.load(ROOT / "runs" / "feat_frame_env12.npy")

    XA = build_features(PF, ENV, 0, 20)
    XC = build_features(PF, ENV, 20, 40)
    XB = build_features(PF, ENV, 0, 40)
    print(f"特征维度 A {XA.shape} / C {XC.shape} / B {XB.shape}")

    t0 = time.time()
    mA, muA, sdA = fit_all(XA, y, nC, seed=0)
    mC, muC, sdC = fit_all(XC, y, nC, seed=1)
    mB, muB, sdB = fit_all(XB, y, nC, seed=2)
    print(f"三个模型训练完成 ({time.time()-t0:.0f}s)")

    torch.save({
        "A": {"state_dict": mA.state_dict(), "mu": muA, "sd": sdA},
        "C": {"state_dict": mC.state_dict(), "mu": muC, "sd": sdC},
        "B": {"state_dict": mB.state_dict(), "mu": muB, "sd": sdB},
        "classes": classes,
        "config": {"n_ch": 8, "n_frames": 40, "sr": 8000, "N": 330,
                   "first_half_frames": [0, 20], "second_half_frames": [20, 40],
                   "mode": "streaming",
                   "policy": "2.5s 给 A；5s 时 A==C 则确认，否则用 B 并标记未确认"},
        "meta": {"cv": {"A_first_half": 0.466, "C_second_half": 0.358, "B_full": 0.496,
                        "agree_rate": 0.381, "acc_when_agree": 0.657,
                        "policy_agree_else_B": 0.502,
                        "policy_abstain": {"acc": 0.657, "coverage": 0.381}}},
    }, ROOT / "models" / "stream-v15.pt")
    print("已保存 models/stream-v15.pt")

    out = {"artifacts": ["models/stream-v15.pt"],
           "cv": {"A": 0.466, "C": 0.358, "B": 0.496,
                  "agree_rate": 0.381, "acc_when_agree": 0.657,
                  "policy_agree_else_B": 0.502,
                  "policy_abstain_acc": 0.657, "policy_abstain_cov": 0.381}}
    (ROOT / "runs" / "stream_v15.json").write_text(
        json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print("→ runs/stream_v15.json")


if __name__ == "__main__":
    main()
