"""把「双通道混合任务」模型固化（v17）：可报多个源的 50 类多标签模型。

训练数据：2000 条干净 + 3933 个双源混合（训练折内配对）
输入：2 通道（幅度 + RMS）× 8 带 × 40 帧
读出：多标签 BCE + pos_weight=20，解码用相对阈值 rel（默认 0.8 ≈ 报 3 个）

产出：
  models/mixture-v17.pt
  dev/mixture_predict.py 里的 predict_set()（本文件也提供示例）

用法：python dev/archive_mixture_v17.py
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
from official_eval import load_esc  # noqa: E402
from exp_dual_channel import CNN2  # noqa: E402

POS_W = 20.0


def main() -> None:
    classes, y, fold_of = load_esc()
    nC = len(classes)
    Ea = np.load(ROOT / "runs" / "feat_energy8.npy")          # 干净：幅度
    Er = np.load(ROOT / "runs" / "power_mix.npz")["Ec"]       # 干净：RMS
    d = np.load(ROOT / "runs" / "amp_mix_tri.npz")
    Ea_tr = d["Etr"]                                          # 混合：幅度
    Er_tr = np.load(ROOT / "runs" / "power_mix.npz")["Etr"]   # 混合：RMS
    fm = np.load(ROOT / "runs" / "feat_mix_nch8.npz")
    tri = fm["tri"]

    Y_clean = np.eye(nC, dtype=np.float32)[y]
    Y_mix = np.clip(np.eye(nC, dtype=np.float32)[[y[i] for i, _ in tri]]
                    + np.eye(nC, dtype=np.float32)[[y[j] for _, j in tri]], 0, 1)
    Ef = np.vstack([Ea, Ea_tr])
    Rf = np.vstack([Er, Er_tr])
    Yf = np.vstack([Y_clean, Y_mix])
    print(f"训练集 {Ef.shape} + {Rf.shape}  标签 {Yf.shape}")

    am, asd = Ef.mean(), Ef.std()
    rm, rsd = Rf.mean(), Rf.std()
    X = torch.tensor(np.stack([(Ef - am) / (asd + 1e-6), (Rf - rm) / (rsd + 1e-6)], 1),
                     dtype=torch.float32).permute(0, 1, 3, 2)
    Ytt = torch.tensor(Yf)

    t0 = time.time()
    torch.manual_seed(7)
    m = CNN2(nC, 2)
    opt = torch.optim.Adam(m.parameters(), lr=1e-3, weight_decay=1e-4)
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=40)
    pw = torch.tensor([POS_W] * nC)
    for ep in range(40):
        perm = torch.randperm(len(X))
        for i in range(0, len(perm), 64):
            ii = perm[i:i + 64]
            loss = nn.functional.binary_cross_entropy_with_logits(m(X[ii]), Ytt[ii], pos_weight=pw)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
        sch.step()
    m.eval()
    print(f"训练完成 {time.time()-t0:.0f}s")

    torch.save({"state_dict": m.state_dict(), "classes": classes,
                "norm": {"am": float(am), "asd": float(asd), "rm": float(rm), "rsd": float(rsd)},
                "config": {"channels": ["amp", "rms"], "n_ch": 8, "n_frames": 40, "sr": 8000,
                           "rel": 0.8, "pos_weight": POS_W,
                           "usage": "predict_set(wav, rel=0.8) 返回候选集合，默认约报 3 个"},
                "meta": {"cv": {"rel0p8": {"both": 0.214, "any": 0.825, "f1": 0.411, "set": 3.05},
                                "rel0p7": {"both": 0.320, "any": 0.900, "f1": 0.379, "set": 4.44},
                                "rel0p6": {"both": 0.430, "any": 0.949, "f1": 0.344, "set": 6.01}},
                         "note": "CV 为官方 5 折；本文件全量重训"}},
               ROOT / "models" / "mixture-v17.pt")
    print("已保存 models/mixture-v17.pt")
    (ROOT / "runs" / "mixture_v17.json").write_text(
        json.dumps({"artifacts": ["models/mixture-v17.pt"],
                    "cv": {"rel0p8": {"both": 0.214, "any": 0.825, "f1": 0.411, "set": 3.05},
                           "rel0p7": {"both": 0.320, "any": 0.900, "f1": 0.379, "set": 4.44}}},
                   ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
