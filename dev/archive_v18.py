"""v18：4 通道（幅度、RMS、两者的 1 秒平滑）+ 平均⊕最大池化。

把「双时间尺度 + 保留瞬态」固化到两个模型：
  models/stream-hybrid-v18.pt   （A'/C'/B' 三窗口）
  models/mixture-v18.pt         （多标签，rel=0.8）

用法：python dev/archive_v18.py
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
from exp_dual_timescale import smooth  # noqa: E402

POS_W = 20.0
NCH_IN = 4


class Net(nn.Module):
    def __init__(self, n_snn=378, n_cls=50, use_mlp=True):
        super().__init__()
        self.use_mlp = use_mlp
        self.f = nn.Sequential(
            nn.Conv2d(NCH_IN, 32, 3, padding=1), nn.BatchNorm2d(32), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(32, 64, 3, padding=1), nn.BatchNorm2d(64), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(64, 128, 3, padding=1), nn.BatchNorm2d(128), nn.ReLU())
        self.avg = nn.AdaptiveAvgPool2d(1)
        self.mx = nn.AdaptiveMaxPool2d(1)
        head_in = 256 + (256 if use_mlp else 0)
        self.mlp = nn.Sequential(nn.Linear(n_snn, 256), nn.ReLU()) if use_mlp else None
        self.h = nn.Sequential(nn.Dropout(0.3), nn.Linear(head_in, 256), nn.ReLU(),
                               nn.Dropout(0.3), nn.Linear(256, n_cls))

    def forward(self, e, x=None):
        z = self.f(e)
        v = torch.cat([self.avg(z).flatten(1), self.mx(z).flatten(1)], 1)
        if self.use_mlp:
            v = torch.cat([v, self.mlp(x)], 1)
        return self.h(v)


def stack4(Ea, Er):
    return np.stack([Ea, Er, smooth(Ea), smooth(Er)], 1)     # (S,4,40,8)


def fit_ce(E, Xs, y, epochs=40, seed=0):
    E = torch.tensor(E, dtype=torch.float32)
    mu, sd = E.mean((0, 2, 3), keepdim=True), E.std((0, 2, 3), keepdim=True) + 1e-6
    Et = ((E - mu) / sd).permute(0, 1, 3, 2)
    sm, ss = Xs.mean(0), Xs.std(0) + 1e-6
    Xt = torch.tensor((Xs - sm) / ss, dtype=torch.float32)
    yt = torch.tensor(y)
    torch.manual_seed(seed)
    m = Net(Xs.shape[1], len(np.unique(y)), True)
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
    return m, {"mu": mu.flatten().tolist(), "sd": sd.flatten().tolist(),
               "sm": sm.tolist(), "ss": ss.tolist()}


def main() -> None:
    classes, y, fold_of = load_esc()
    nC = len(classes)
    Ea = np.load(ROOT / "runs" / "feat_energy8.npy")
    Er = np.load(ROOT / "runs" / "power_mix.npz")["Ec"]
    PF = np.load(ROOT / "runs" / "feat_perframe.npy")
    ENV = np.load(ROOT / "runs" / "feat_frame_env12.npy")
    ALL = stack4(Ea, Er)

    t0 = time.time()
    bundle = {"classes": classes, "config": {
        "mode": "streaming-hybrid-v18", "channels": ["amp", "rms", "amp_smooth1s", "rms_smooth1s"],
        "pooling": "avg+max", "n_ch": 8, "n_frames": 40, "sr": 8000, "N": 330,
        "first_half": [0, 20], "second_half": [20, 40], "tau": 0.40}}
    for k, (a, b, seed) in {"A": (0, 20, 0), "C": (20, 40, 100), "B": (0, 40, 200)}.items():
        m, norm = fit_ce(ALL[:, :, a:b, :], build_features(PF, ENV, a, b), y, seed=seed)
        bundle[k] = {"state_dict": m.state_dict(), "n_frames": b - a, "norm": norm}
        print(f"{k}' 完成")
    bundle["meta"] = {"cv": {"A_2p5s": 0.552, "C": 0.412, "B_5s": 0.603, "overall": 0.606},
                      "verification": {"tau0.30": {"coverage": 0.654, "acc": 0.730},
                                       "tau0.40": {"coverage": 0.572, "acc": 0.775},
                                       "tau0.50": {"coverage": 0.504, "acc": 0.814}}}
    torch.save(bundle, ROOT / "models" / "stream-hybrid-v18.pt")
    print("已保存 models/stream-hybrid-v18.pt")

    # 混合模型
    _am = np.load(ROOT / "runs" / "amp_mix_tri.npz")
    _pm = np.load(ROOT / "runs" / "power_mix.npz")
    fm = np.load(ROOT / "runs" / "feat_mix_nch8.npz")
    tri = fm["tri"]
    Ef = np.concatenate([stack4(Ea, Er), stack4(_am["Etr"], _pm["Etr"])], 0)
    Yf = np.vstack([np.eye(nC, dtype=np.float32)[y],
                    np.clip(np.eye(nC, dtype=np.float32)[[y[i] for i, _ in tri]]
                            + np.eye(nC, dtype=np.float32)[[y[j] for _, j in tri]], 0, 1)])
    E = torch.tensor(Ef, dtype=torch.float32)
    mu, sd = E.mean((0, 2, 3), keepdim=True), E.std((0, 2, 3), keepdim=True) + 1e-6
    X = ((E - mu) / sd).permute(0, 1, 3, 2)
    Ytt = torch.tensor(Yf)
    torch.manual_seed(7)
    mm = Net(378, nC, False)
    opt = torch.optim.Adam(mm.parameters(), lr=1e-3, weight_decay=1e-4)
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=40)
    pw = torch.tensor([POS_W] * nC)
    for ep in range(40):
        perm = torch.randperm(len(X))
        for i in range(0, len(perm), 64):
            ii = perm[i:i + 64]
            loss = nn.functional.binary_cross_entropy_with_logits(mm(X[ii]), Ytt[ii], pos_weight=pw)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
        sch.step()
    mm.eval()
    torch.save({"state_dict": mm.state_dict(), "classes": classes,
                "norm": {"mu": mu.flatten().tolist(), "sd": sd.flatten().tolist()},
                "config": {"channels": ["amp", "rms", "amp_smooth1s", "rms_smooth1s"],
                           "pooling": "avg+max", "rel": 0.8, "n_ch": 8, "n_frames": 40, "sr": 8000},
                "meta": {"cv": {"rel0p8": {"both": 0.225, "any": 0.842, "f1": 0.477, "set": 2.5},
                                "rel0p7": {"both": 0.320, "any": 0.900, "f1": 0.379}}}},
               ROOT / "models" / "mixture-v18.pt")
    print(f"已保存 models/mixture-v18.pt（总耗时 {time.time()-t0:.0f}s）")

    (ROOT / "runs" / "v18.json").write_text(json.dumps({
        "stream": bundle["meta"], "mixture": {"rel0p8": {"both": 0.225, "any": 0.842, "f1": 0.477, "set": 2.5}}
    }, ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
