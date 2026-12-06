"""存档 v19：mel 谱 + SNN 混合（单源批量模型）。

训练：2000 条全量；输入 = 64×300 mel 谱（CNN 分支）+ 378 维 SNN 特征（MLP 分支）
产出：models/mel-hybrid-v19.pt

用法：python dev/archive_mel_v19.py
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
from exp_mel_cnn import HybridMel  # noqa: E402
from exp_verify_second_half import build_features  # noqa: E402


def main() -> None:
    classes, y, fold_of = load_esc()
    nC = len(classes)
    MEL = np.load(ROOT / "runs" / "mel64_8k.npy")
    PF = np.load(ROOT / "runs" / "feat_perframe.npy")
    ENV = np.load(ROOT / "runs" / "feat_frame_env12.npy")
    Xs = build_features(PF, ENV, 0, 40)

    E = torch.tensor(MEL[:, None, :, :])
    mu, sd = E.mean(), E.std() + 1e-6
    A = (E - mu) / sd
    sm, ss = Xs.mean(0), Xs.std(0) + 1e-6
    Xa = torch.tensor((Xs - sm) / ss, dtype=torch.float32)
    yt = torch.tensor(y)

    t0 = time.time()
    torch.manual_seed(11)
    m = HybridMel(Xs.shape[1], nC)
    opt = torch.optim.Adam(m.parameters(), lr=1e-3, weight_decay=1e-4)
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=30)
    lf = nn.CrossEntropyLoss(label_smoothing=0.05)
    for ep in range(30):
        perm = torch.randperm(len(A))
        for i in range(0, len(perm), 64):
            ii = perm[i:i + 64]
            loss = lf(m(A[ii], Xa[ii]), yt[ii])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
        sch.step()
    m.eval()
    print(f"训练完成 {time.time()-t0:.0f}s")

    torch.save({"state_dict": m.state_dict(), "classes": classes,
                "norm": {"mu": float(mu), "sd": float(sd), "sm": sm.tolist(), "ss": ss.tolist()},
                "config": {"mode": "batch-mel", "n_mel": 64, "n_fft": 512, "hop": 160, "sr": 8000,
                           "frames": int(MEL.shape[2]),
                           "structure": "64x300 mel -> CNN(32/64/128, avg+max) || (378) -> MLP(256) -> 256 -> 50"},
                "meta": {"cv": {"acc": 0.666, "std": 0.008},
                         "note": "CV 为官方 5 折；本文件全量重训"}},
               ROOT / "models" / "mel-hybrid-v19.pt")
    print("已保存 models/mel-hybrid-v19.pt")
    (ROOT / "runs" / "mel_v19.json").write_text(json.dumps(
        {"artifact": "models/mel-hybrid-v19.pt", "cv_acc": 0.666, "cv_std": 0.008},
        ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
