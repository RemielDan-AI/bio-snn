"""存档 v19 流式 mel 模型：A'(0–125) / C'(125–250) / B'(0–250) 全量重训。

产出 models/stream-hybrid-v19.pt

用法：python dev/archive_stream_mel.py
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

WIN = {"A": (0, 125, 0, 20, 0), "C": (125, 250, 20, 40, 100), "B": (0, 250, 0, 40, 200)}


def fit(MEL, Xs, y, a, b, nC, epochs=30, seed=0):
    E = torch.tensor(MEL[:, None, :, a:b])
    mu, sd = E.mean(), E.std() + 1e-6
    A = (E - mu) / sd
    sm, ss = Xs.mean(0), Xs.std(0) + 1e-6
    Xa = torch.tensor((Xs - sm) / ss, dtype=torch.float32)
    yt = torch.tensor(y)
    torch.manual_seed(seed)
    m = HybridMel(Xs.shape[1], nC)
    opt = torch.optim.Adam(m.parameters(), lr=1e-3, weight_decay=1e-4)
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    lf = nn.CrossEntropyLoss(label_smoothing=0.05)
    for ep in range(epochs):
        perm = torch.randperm(len(A))
        for i in range(0, len(perm), 64):
            ii = perm[i:i + 64]
            loss = lf(m(A[ii], Xa[ii]), yt[ii])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
        sch.step()
    m.eval()
    return m, {"mu": float(mu), "sd": float(sd), "sm": sm.tolist(), "ss": ss.tolist()}


def main() -> None:
    classes, y, fold_of = load_esc()
    nC = len(classes)
    MEL = np.load(ROOT / "runs" / "mel64_8k.npy")
    PF = np.load(ROOT / "runs" / "feat_perframe.npy")
    ENV = np.load(ROOT / "runs" / "feat_frame_env12.npy")

    bundle = {"classes": classes, "config": {
        "mode": "streaming-mel-v19", "n_mel": 64, "n_fft": 512, "hop": 160, "sr": 8000,
        "frames": int(MEL.shape[2]), "windows": {"A": [0, 125], "C": [125, 250], "B": [0, 250]},
        "tau": 0.40,
        "structure": "mel64 x W -> CNN(32/64/128, avg+max) || (378 SNN) -> MLP(256) -> 256 -> 50"}}
    t0 = time.time()
    for k, (a, b, fa, fb, seed) in WIN.items():
        Xs = build_features(PF, ENV, fa, fb)
        m, norm = fit(MEL, Xs, y, a, b, nC, seed=seed)
        bundle[k] = {"state_dict": m.state_dict(), "frames": [a, b], "norm": norm}
        print(f"{k}' 完成（mel {a}–{b}）", flush=True)
    bundle["meta"] = {
        "cv": {"A_2p5s": 0.655, "C": 0.488, "B_5s": 0.675, "overall": 0.682},
        "verification": {"tau0.30": {"coverage": 0.700, "acc": 0.811},
                         "tau0.40": {"coverage": 0.613, "acc": 0.852},
                         "tau0.50": {"coverage": 0.518, "acc": 0.886},
                         "tau0.60": {"coverage": 0.426, "acc": 0.927}},
        "note": "CV 为官方 5 折；本文件全量重训"}
    torch.save(bundle, ROOT / "models" / "stream-hybrid-v19.pt")
    print(f"已保存 models/stream-hybrid-v19.pt（{(time.time()-t0)/60:.1f} 分钟）")
    (ROOT / "runs" / "stream_mel_v19.json").write_text(
        json.dumps(bundle["meta"], ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
