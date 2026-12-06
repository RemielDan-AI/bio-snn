"""轻量注意力：只对 8 个频带做「门控加权」，不引入 Transformer 的参数量。

三个对照（同一份 8 频带特征、官方 5 折、BCE pos_weight=20）：
  MLP          现行：378 维全连接
  GATE         频带均值 × softmax 权重（8 个可学参数）+ 全连接
  ATTN8        8 个频带 token（各 = 该带计数的均值/方差 2 维）+ 单头自注意力 + 池化

目的：判断「注意力」本身有用，还是只有大模型才没用。

用法：python dev/exp_light_attention.py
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
from run_eval import load_temporal  # noqa: E402
from exp_fast_stdp import NF  # noqa: E402
from exp_fullband import NetBand, load_wav_sr  # noqa: E402

ESC = ROOT.parent / "audio-cnn" / "data" / "ESC-50-master"
NCH, N, L = 8, 330, (330 / 1200.0) ** (1 / 3)
POS_W = 20.0


class Gate(nn.Module):
    def __init__(self, nb, nt, ncls, hidden=256):
        super().__init__()
        self.alpha = nn.Parameter(torch.zeros(nb))
        self.net = nn.Sequential(nn.Linear(nb + nt, hidden), nn.ReLU(), nn.Dropout(0.3),
                                 nn.Linear(hidden, ncls))

    def forward(self, b, t):
        w = torch.softmax(self.alpha, 0)
        return self.net(torch.cat([b * w, t], 1))


class Attn8(nn.Module):
    def __init__(self, d=16, ncls=50, nt=48):
        super().__init__()
        self.proj = nn.Linear(2, d)
        self.temp = nn.Linear(nt, d)
        self.att = nn.Linear(d, 1)
        self.head = nn.Linear(d, ncls)

    def forward(self, tok, tmp):
        x = self.proj(tok)                      # (B, 8, d)
        q = self.temp(tmp).unsqueeze(1)         # (B, 1, d)
        a = torch.softmax(self.att(torch.tanh(x + q)).squeeze(-1), -1)
        pooled = (x * a.unsqueeze(-1)).sum(1)
        return self.head(pooled)


def train(model, feed_tr, Y, feed_te, nC, epochs=200, seed=0):
    torch.manual_seed(seed)
    opt = torch.optim.Adam(model.parameters(), lr=1e-3, weight_decay=1e-3)
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    pw = torch.tensor([POS_W] * nC)
    for ep in range(epochs):
        perm = torch.randperm(len(Y))
        for i in range(0, len(perm), 128):
            ii = perm[i:i + 128]
            out = model(*[x[ii] for x in feed_tr])
            loss = nn.functional.binary_cross_entropy_with_logits(out, Y[ii], pos_weight=pw)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
        sch.step()
    model.eval()
    with torch.no_grad():
        return torch.sigmoid(model(*feed_te)).numpy()


def main() -> None:
    classes, y, fold_of = load_esc(ESC / "meta" / "esc50.csv")
    folds = official_folds(fold_of)
    nC = len(classes)
    import csv
    rows = list(csv.DictReader(open(ESC / "meta" / "esc50.csv", encoding="utf-8")))
    by = {}
    for r in rows:
        by.setdefault(r["category"], []).append(ESC / "audio" / r["filename"])
    paths = [p for c in classes for p in by[c]]
    temporal = load_temporal(ESC)["temporal_feats"]
    W = [load_wav_sr(p, 8000) for p in paths]
    T = np.array([temporal(w, n_frames=NF) for w in W], dtype=np.float32)
    net = NetBand(n=N, n_ch=NCH, L=L, seed=1, sr=8000, fmin=100, fmax=3500)
    Fc = np.load(ROOT / "runs" / f"feat_nch{NCH}.npz")["F"]
    groups = [np.where(net.ch == c)[0] for c in range(NCH)]
    Bc = np.stack([Fc[:, g].mean(1) for g in groups], 1).astype(np.float32)
    Vc = np.stack([Fc[:, g].std(1) for g in groups], 1).astype(np.float32)

    out = {}
    t0 = time.time()
    for name in ("MLP", "GATE", "ATTN8"):
        accs = []
        for f, (tr, te) in enumerate(folds):
            if name == "MLP":
                Xtr = np.hstack([Fc[tr], T[tr]])
                Xte = np.hstack([Fc[te], T[te]])
                mu, sd = Xtr.mean(0), Xtr.std(0) + 1e-6
                m = nn.Sequential(nn.Linear(Xtr.shape[1], 512), nn.ReLU(), nn.Dropout(0.3),
                                  nn.Linear(512, nC))
                pr = train(m, [torch.tensor((Xtr - mu) / sd, dtype=torch.float32)],
                           torch.tensor(np.eye(nC, dtype=np.float32)[y[tr]]),
                           [torch.tensor((Xte - mu) / sd, dtype=torch.float32)], nC, seed=1000 + f)
            elif name == "GATE":
                m = Gate(NCH, T.shape[1], nC)
                mu_b, sd_b = Bc[tr].mean(0), Bc[tr].std(0) + 1e-6
                mu_t, sd_t = T[tr].mean(0), T[tr].std(0) + 1e-6
                pr = train(m,
                           [torch.tensor((Bc[tr] - mu_b) / sd_b, dtype=torch.float32),
                            torch.tensor((T[tr] - mu_t) / sd_t, dtype=torch.float32)],
                           torch.tensor(np.eye(nC, dtype=np.float32)[y[tr]]),
                           [torch.tensor((Bc[te] - mu_b) / sd_b, dtype=torch.float32),
                            torch.tensor((T[te] - mu_t) / sd_t, dtype=torch.float32)], nC, seed=1000 + f)
            else:
                m = Attn8(ncls=nC, nt=T.shape[1])
                tok_tr = np.stack([Bc[tr], Vc[tr]], -1)
                tok_te = np.stack([Bc[te], Vc[te]], -1)
                mu_b, sd_b = tok_tr.mean((0, 1)), tok_tr.std((0, 1)) + 1e-6
                mu_t, sd_t = T[tr].mean(0), T[tr].std(0) + 1e-6
                pr = train(m,
                           [torch.tensor((tok_tr - mu_b) / sd_b, dtype=torch.float32),
                            torch.tensor((T[tr] - mu_t) / sd_t, dtype=torch.float32)],
                           torch.tensor(np.eye(nC, dtype=np.float32)[y[tr]]),
                           [torch.tensor((tok_te - mu_b) / sd_b, dtype=torch.float32),
                            torch.tensor((T[te] - mu_t) / sd_t, dtype=torch.float32)], nC, seed=1000 + f)
            accs.append(float(np.mean(pr.argmax(1) == y[te])))
        out[name] = round(float(np.mean(accs)), 4)
        print(f"{name:6s} 单源 {out[name]:.4f}  ({time.time()-t0:.0f}s)")

    (ROOT / "runs" / "light_attention.json").write_text(
        json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print("→ runs/light_attention.json")


if __name__ == "__main__":
    main()
