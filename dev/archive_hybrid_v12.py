"""把「混合读出」固化并留档（v12）：能量图 CNN + SNN 特征 MLP → 拼接 → 50 类。

产出：
  models/hybrid-v12.pt        权重 + 配置 + 词表 + CV 成绩
  runs/hybrid_v12.json        官方 5 折结果与输入规模

输入：
  能量图  8 带 × 40 帧（320 个数）
  SNN 特征 330 发放计数 + 48 时间特征（378 个数）

用法：python dev/archive_hybrid_v12.py
"""
from __future__ import annotations

import csv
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
from run_eval import load_temporal  # noqa: E402
from exp_fast_stdp import NF  # noqa: E402
from exp_fullband import NetBand, load_wav_sr  # noqa: E402

ESC = ROOT.parent / "audio-cnn" / "data" / "ESC-50-master"
SR, NCH, N, L = 8000, 8, 330, (330 / 1200.0) ** (1 / 3)


class Hybrid(nn.Module):
    def __init__(self, n_cls=50, n_snn=378):
        super().__init__()
        self.cnn = nn.Sequential(
            nn.Conv2d(1, 32, 3, padding=1), nn.BatchNorm2d(32), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(32, 64, 3, padding=1), nn.BatchNorm2d(64), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(64, 128, 3, padding=1), nn.BatchNorm2d(128), nn.ReLU(),
            nn.AdaptiveAvgPool2d(1), nn.Flatten())
        self.mlp = nn.Sequential(nn.Linear(n_snn, 256), nn.ReLU(), nn.Dropout(0.3))
        self.head = nn.Sequential(nn.Linear(128 + 256, 256), nn.ReLU(), nn.Dropout(0.3),
                                  nn.Linear(256, n_cls))

    def forward(self, e, x):
        return self.head(torch.cat([self.cnn(e), self.mlp(x)], 1))


def main() -> None:
    classes, y, fold_of = load_esc(ESC / "meta" / "esc50.csv")
    folds = official_folds(fold_of)
    nC = len(classes)
    rows = list(csv.DictReader(open(ESC / "meta" / "esc50.csv", encoding="utf-8")))
    by = {}
    for r in rows:
        by.setdefault(r["category"], []).append(ESC / "audio" / r["filename"])
    paths = [p for c in classes for p in by[c]]
    W = [load_wav_sr(p, SR) for p in paths]

    net = NetBand(n=N, n_ch=NCH, L=L, seed=1, sr=SR, fmin=100, fmax=3500)
    E = np.array([net.band_energy(w) for w in W], dtype=np.float32)       # (S, 40, 8)
    Fc = np.load(ROOT / "runs" / f"feat_nch{NCH}.npz")["F"]               # (S, 330)
    temporal = load_temporal(ESC)["temporal_feats"]
    T = np.array([temporal(w, n_frames=NF) for w in W], dtype=np.float32)  # (S, 48)
    Xsnn = np.hstack([Fc, T]).astype(np.float32)

    Emap = torch.tensor(E).permute(0, 2, 1).unsqueeze(1)                  # (S,1,8,40)
    e_mu, e_sd = Emap.mean(), Emap.std()
    Emap = (Emap - e_mu) / (e_sd + 1e-6)
    s_mu, s_sd = Xsnn.mean(0), Xsnn.std(0) + 1e-6
    Xn = (Xsnn - s_mu) / s_sd
    yt = torch.tensor(y)

    def fit(tr, epochs, seed):
        torch.manual_seed(seed)
        m = Hybrid(nC, Xsnn.shape[1])
        opt = torch.optim.Adam(m.parameters(), lr=1e-3, weight_decay=1e-4)
        sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
        lf = nn.CrossEntropyLoss(label_smoothing=0.05)
        A, X = Emap[tr], torch.tensor(Xn[tr], dtype=torch.float32)
        for ep in range(epochs):
            perm = torch.randperm(len(tr))
            for i in range(0, len(perm), 64):
                ii = perm[i:i + 64]
                loss = lf(m(A[ii], X[ii]), yt[tr][ii])
                opt.zero_grad(set_to_none=True)
                loss.backward()
                opt.step()
            sch.step()
        m.eval()
        return m

    # 5 折 CV（留档成绩）
    accs = []
    t0 = time.time()
    for f, (tr, te) in enumerate(folds):
        m = fit(tr, 30, 1000 + f)
        with torch.no_grad():
            pr = m(Emap[te], torch.tensor(Xn[te], dtype=torch.float32)).argmax(1).numpy()
        accs.append(float(np.mean(pr == y[te])))
    print(f"官方 5 折 CV：{np.mean(accs):.4f} ± {np.std(accs):.4f}  ({time.time()-t0:.0f}s)")

    # 全量训练一个可部署模型
    m = fit(np.arange(len(y)), 40, 0)
    torch.save({"state_dict": m.state_dict(), "classes": classes,
                "e_mu": float(e_mu), "e_sd": float(e_sd), "s_mu": s_mu, "s_sd": s_sd,
                "config": {"n_ch": NCH, "n_frames": NF, "sr": SR, "N": N,
                           "drive": 2.0, "syn": 1.0, "A_plus": 0.4, "A_minus": 0.2,
                           "readout": "energy-CNN(1x8x40) + SNN-MLP(378) -> concat"},
                "meta": {"cv_acc": round(float(np.mean(accs)), 4),
                         "cv_std": round(float(np.std(accs)), 4),
                         "input_numbers": 320 + 378}},
               ROOT / "models" / "hybrid-v12.pt")
    print("已保存 models/hybrid-v12.pt")

    out = {"cv_acc": round(float(np.mean(accs)), 4), "cv_std": round(float(np.std(accs)), 4),
           "input_energy_numbers": 320, "input_snn_numbers": 378,
           "params": int(sum(p.numel() for p in m.parameters()))}
    (ROOT / "runs" / "hybrid_v12.json").write_text(
        json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print("→ runs/hybrid_v12.json")


if __name__ == "__main__":
    main()
