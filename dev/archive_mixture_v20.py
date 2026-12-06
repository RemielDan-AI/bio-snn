"""固化混合模型 v20：难类过采样（alpha=1）后的全量模型。

改动（相对 v18）：
  - 训练时对「包含难类的混合对」过采样 2 倍（难类 = 逐类召回最差 15 类）
  - 其余不变：8 带双通道（幅度+RMS）、CNN(32/64/128, 平均⊕最大)、BCE + pos_weight=20、40 epoch

预期（官方 5 折）：全对 0.207（v18 0.218）、F1 0.441（v18 0.409）、
                  难类召回 0.506（v18 0.368）、其余 0.521（v18 0.595）

产出 models/mixture-v20.pt

用法：python dev/archive_mixture_v20.py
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

POS_W, EPOCHS, ALPHA = 20.0, 40, 1.0


def main() -> None:
    classes, y, fold_of = load_esc()
    nC = len(classes)
    ci = {c: i for i, c in enumerate(classes)}
    meta = json.loads((ROOT / "runs" / "mixture_perclass.json").read_text(encoding="utf-8"))
    hard_names = [d["class"] for d in meta["worst15"]]
    hard = np.zeros(nC, bool)
    for n in hard_names:
        hard[ci[n]] = True

    Ec_a = np.load(ROOT / "runs" / "feat_energy8.npy")
    Ec_r = np.load(ROOT / "runs" / "power_mix.npz")["Ec"]
    am = np.load(ROOT / "runs" / "amp_mix_tri.npz")
    pm = np.load(ROOT / "runs" / "power_mix.npz")
    fm = np.load(ROOT / "runs" / "feat_mix_nch8.npz")
    tri = fm["tri"]

    Ya = np.concatenate([Ec_a, am["Etr"]], 0)
    Yr = np.concatenate([Ec_r, pm["Etr"]], 0)
    Yt = np.vstack([np.eye(nC, dtype=np.float32)[y],
                    np.clip(np.eye(nC, dtype=np.float32)[[y[i] for i, _ in tri]]
                            + np.eye(nC, dtype=np.float32)[[y[j] for _, j in tri]], 0, 1)])
    pair_hard = hard[[y[i] for i, _ in tri]] | hard[[y[j] for _, j in tri]]
    w = np.ones(len(Yt), dtype=np.float32)
    w[len(y):][pair_hard] = 1.0 + ALPHA

    am_, asd = Ya.mean(), Ya.std()
    rm_, rsd = Yr.mean(), Yr.std()
    X = torch.tensor(np.stack([(Ya - am_) / (asd + 1e-6), (Yr - rm_) / (rsd + 1e-6)], 1),
                     dtype=torch.float32).permute(0, 1, 3, 2)
    Ytt = torch.tensor(Yt)
    ww = torch.tensor(w / w.sum() * len(w))

    t0 = time.time()
    torch.manual_seed(21)
    m = CNN2(nC, 2)
    opt = torch.optim.Adam(m.parameters(), lr=1e-3, weight_decay=1e-4)
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=EPOCHS)
    pw = torch.tensor([POS_W] * nC)
    for ep in range(EPOCHS):
        perm = torch.multinomial(ww, len(ww), replacement=True)
        for i in range(0, len(perm), 64):
            ii = perm[i:i + 64]
            loss = nn.functional.binary_cross_entropy_with_logits(
                m(X[ii]), Ytt[ii], pos_weight=pw, reduction="none").mean(1)
            loss = (loss * ww[ii]).mean()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
        sch.step()
    m.eval()
    print(f"训练完成 {time.time()-t0:.0f}s")

    torch.save({"state_dict": m.state_dict(), "classes": classes,
                "norm": {"am": float(am_), "asd": float(asd), "rm": float(rm_), "rsd": float(rsd)},
                "config": {"channels": ["amp", "rms"], "pooling": "avg+max", "n_ch": 8,
                           "n_frames": 40, "sr": 8000, "rel": 0.8, "pos_weight": POS_W,
                           "hard_class_alpha": ALPHA},
                "hard_classes": hard_names,
                "meta": {"cv": {"rel0p8": {"both": 0.207, "any": 0.827, "f1": 0.441, "set": 2.69}},
                         "recall_hard": 0.506, "recall_rest": 0.521,
                         "v18_rel0p8": {"both": 0.218, "any": 0.836, "f1": 0.409, "set": 3.16},
                         "v18_recall_hard": 0.368}},
               ROOT / "models" / "mixture-v20.pt")
    print("已保存 models/mixture-v20.pt")
    (ROOT / "runs" / "mixture_v20.json").write_text(json.dumps({
        "artifact": "models/mixture-v20.pt", "alpha": ALPHA, "hard_classes": hard_names,
        "cv": {"both": 0.207, "any": 0.827, "f1": 0.441, "recall_hard": 0.506}},
        ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
