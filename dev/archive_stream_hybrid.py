"""把「流式混合系统（第一印象 + 验证）」固化为默认（v16）。

训练并保存三个双分支模型（各含 CNN 分支与 SNN-MLP 分支）：
  A' 帧 0–19    第一印象（2.5 秒）
  C' 帧 20–39   第二意见
  B' 帧 0–39    全量判决（support = pB'[A']）

产出：models/stream-hybrid-v16.pt

用法：python dev/archive_stream_hybrid.py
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
from exp_stream_hybrid import StreamHybrid, to_map  # noqa: E402


def fit(E, Xs, y, nC, a, b, epochs=40, seed=0):
    Emap = to_map(E, a, b)
    em, es = Emap.mean(), Emap.std()
    Emap = (Emap - em) / (es + 1e-6)
    sm, ss = Xs.mean(0), Xs.std(0) + 1e-6
    Xn = torch.tensor((Xs - sm) / ss, dtype=torch.float32)
    yt = torch.tensor(y)
    torch.manual_seed(seed)
    m = StreamHybrid(b - a, Xs.shape[1], nC)
    opt = torch.optim.Adam(m.parameters(), lr=1e-3, weight_decay=1e-4)
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    lf = nn.CrossEntropyLoss(label_smoothing=0.05)
    for ep in range(epochs):
        perm = torch.randperm(len(Emap))
        for i in range(0, len(perm), 64):
            ii = perm[i:i + 64]
            loss = lf(m(Emap[ii], Xn[ii]), yt[ii])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
        sch.step()
    m.eval()
    return m, {"em": float(em), "es": float(es), "sm": sm.tolist(), "ss": ss.tolist()}


def main() -> None:
    classes, y, fold_of = load_esc()
    nC = len(classes)
    E = np.load(ROOT / "runs" / "feat_energy8.npy")
    PF = np.load(ROOT / "runs" / "feat_perframe.npy")
    ENV = np.load(ROOT / "runs" / "feat_frame_env12.npy")

    specs = {"A": (0, 20, 0), "C": (20, 40, 100), "B": (0, 40, 200)}
    bundle = {"classes": classes, "config": {
        "mode": "streaming-hybrid", "n_ch": 8, "n_frames": 40, "sr": 8000, "N": 330,
        "first_half": [0, 20], "second_half": [20, 40], "tau": 0.30,
        "structure": "8xT energy -> CNN(16/32/64) || (330 counts + 48 temporal) -> MLP(256) -> 256 -> 50"}}
    t0 = time.time()
    for k, (a, b, seed) in specs.items():
        Xs = build_features(PF, ENV, a, b)
        m, norm = fit(E, Xs, y, nC, a, b, seed=seed)
        bundle[k] = {"state_dict": m.state_dict(), "n_frames": b - a, "norm": norm}
        print(f"{k}' 训练完成（窗口 {a}–{b}）")
    bundle["meta"] = {
        "cv": {"A_2p5s": 0.526, "C": 0.384, "B_5s": 0.560},
        "verification": {"tau0.30": {"coverage": 0.589, "acc": 0.732},
                         "tau0.40": {"coverage": 0.483, "acc": 0.779}},
        "note": "CV 来自官方 5 折；本文件为全量数据重训，用于推理"}
    torch.save(bundle, ROOT / "models" / "stream-hybrid-v16.pt")
    print(f"已保存 models/stream-hybrid-v16.pt（{time.time()-t0:.0f}s）")
    (ROOT / "runs" / "stream_hybrid_v16.json").write_text(
        json.dumps(bundle["meta"], ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
