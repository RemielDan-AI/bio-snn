"""把双通道（幅度 + RMS）流式混合固化为默认（v17）。

产出 models/stream-hybrid-v17.pt：A'/C'/B' 三组双通道双分支权重。

用法：python dev/archive_dual_stream.py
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
from exp_verify_second_half import build_features  # noqa: E402
from exp_dual_stream import DualStream  # noqa: E402


def fit(Ea, Er, Xs, y, nC, a, b, epochs=40, seed=0):
    A = torch.tensor(Ea[:, a:b, :]).permute(0, 2, 1).unsqueeze(1)
    R = torch.tensor(Er[:, a:b, :]).permute(0, 2, 1).unsqueeze(1)
    E = torch.cat([A, R], 1)
    em, es = E.mean(), E.std()
    sm, ss = Xs.mean(0), Xs.std(0) + 1e-6
    Et = (E - em) / (es + 1e-6)
    Xt = torch.tensor((Xs - sm) / ss, dtype=torch.float32)
    yt = torch.tensor(y)
    torch.manual_seed(seed)
    m = DualStream(Xs.shape[1], nC, 2)
    opt = torch.optim.Adam(m.parameters(), lr=1e-3, weight_decay=1e-4)
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    lf = nn.CrossEntropyLoss(label_smoothing=0.05)
    for ep in range(epochs):
        perm = torch.randperm(len(Et))
        for i in range(0, len(perm), 64):
            ii = perm[i:i + 64]
            loss = lf(m(Et[ii], Xt[ii]), yt[ii])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
        sch.step()
    m.eval()
    return m, {"em": float(em), "es": float(es), "sm": sm.tolist(), "ss": ss.tolist()}


def main() -> None:
    classes, y, fold_of = load_esc()
    nC = len(classes)
    Ea = np.load(ROOT / "runs" / "feat_energy8.npy")
    Er = np.load(ROOT / "runs" / "power_mix.npz")["Ec"]
    PF = np.load(ROOT / "runs" / "feat_perframe.npy")
    ENV = np.load(ROOT / "runs" / "feat_frame_env12.npy")

    bundle = {"classes": classes, "config": {
        "mode": "streaming-hybrid-dual", "n_ch": 8, "n_frames": 40, "sr": 8000, "N": 330,
        "channels": ["amp", "rms"], "first_half": [0, 20], "second_half": [20, 40],
        "tau": 0.30, "structure": "2x8xT (amp+rms) -> CNN(32/64/128) || (330+48) -> MLP(256) -> 256 -> 50"}}
    t0 = time.time()
    for k, (a, b, seed) in {"A": (0, 20, 0), "C": (20, 40, 100), "B": (0, 40, 200)}.items():
        Xs = build_features(PF, ENV, a, b)
        m, norm = fit(Ea, Er, Xs, y, nC, a, b, seed=seed)
        bundle[k] = {"state_dict": m.state_dict(), "n_frames": b - a, "norm": norm}
        print(f"{k}' 完成（帧 {a}–{b}）")
    bundle["meta"] = {
        "cv": {"A_2p5s": 0.547, "C": 0.404, "B_5s": 0.589, "overall": 0.596},
        "verification": {"tau0.30": {"coverage": 0.613, "acc": 0.754},
                         "tau0.40": {"coverage": 0.543, "acc": 0.793},
                         "tau0.50": {"coverage": 0.478, "acc": 0.820}},
        "note": "双通道（幅度+RMS）；CV 来自官方 5 折，本文件为全量重训"}
    torch.save(bundle, ROOT / "models" / "stream-hybrid-v17.pt")
    print(f"已保存 models/stream-hybrid-v17.pt（{time.time()-t0:.0f}s）")
    (ROOT / "runs" / "stream_hybrid_v17.json").write_text(
        json.dumps(bundle["meta"], ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
