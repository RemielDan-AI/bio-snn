"""在读出层加注意力：以「频带」为 token，做自注意力 + 注意力池化。

特征组织（8 频带默认配置）：
  330 个神经元计数 → 按所属频带分成 8 组（每组 ~41 个，padding 到相同长度）
  每组经共享线性投影 → d_model=32 的 token，加频带位置编码
  48 维时间特征 → 第 9 个 token
  → 1~2 层 TransformerEncoder（自注意力）
  → 注意力池化（learned query）→ 50 类 BCE

对照：现行 MLP-512（单源 0.4995 / 混合 top1 0.4348）

用法：python dev/exp_attention_readout.py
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
from exp_fast_stdp import FastSTDPNet, NF  # noqa: E402
from exp_fullband import NetBand  # noqa: E402

ESC = ROOT.parent / "audio-cnn" / "data" / "ESC-50-master"
NCH = 8
N, L = 330, (330 / 1200.0) ** (1 / 3)
POS_W = 20.0
D_MODEL, NHEAD = 32, 4


def build_tokens(F, ch, n_ch=NCH):
    """把 (S, N) 的计数按频带切组，padding 到相同长度 → (S, n_ch, maxlen)。"""
    groups = [np.where(ch == c)[0] for c in range(n_ch)]
    maxlen = max(len(g) for g in groups)
    T = np.zeros((F.shape[0], n_ch, maxlen), dtype=np.float32)
    for c, g in enumerate(groups):
        T[:, c, :len(g)] = F[:, g]
    return T, maxlen


class AttnReadout(nn.Module):
    def __init__(self, maxlen, n_temporal, n_ch=NCH, n_cls=50, d=D_MODEL, layers=1):
        super().__init__()
        self.proj = nn.Linear(maxlen, d)
        self.temp = nn.Linear(n_temporal, d)
        self.pos = nn.Parameter(torch.zeros(n_ch + 1, d))
        enc = nn.TransformerEncoderLayer(d_model=d, nhead=NHEAD, dim_feedforward=64,
                                         dropout=0.1, batch_first=True, norm_first=True)
        self.enc = nn.TransformerEncoder(enc, num_layers=layers)
        self.q = nn.Parameter(torch.zeros(1, 1, d))
        self.head = nn.Linear(d, n_cls)
        self.n_ch = n_ch

    def forward(self, tok, tmp):
        B = tok.shape[0]
        x = torch.cat([self.proj(tok), self.temp(tmp).unsqueeze(1)], 1)   # (B, n_ch+1, d)
        x = x + self.pos[: x.shape[1]]
        x = self.enc(x)
        att = torch.softmax((x @ self.q.squeeze(0).unsqueeze(-1)).squeeze(-1) / (x.shape[-1] ** 0.5), -1)
        pooled = (x * att.unsqueeze(-1)).sum(1)
        return self.head(pooled)


def train_eval(tok_tr, tmp_tr, Y_tr, tok_te, tmp_te, nC, epochs=200, seed=1000, eval_mode="bce"):
    torch.manual_seed(seed)
    mu_t, sd_t = tok_tr.mean((0, 1)), tok_tr.std((0, 1)) + 1e-6
    tok_tr = (tok_tr - mu_t) / sd_t
    tok_te = (tok_te - mu_t) / sd_t
    mu_p, sd_p = tmp_tr.mean(0), tmp_tr.std(0) + 1e-6
    tmp_tr = (tmp_tr - mu_p) / sd_p
    tmp_te = (tmp_te - mu_p) / sd_p
    A = torch.tensor(tok_tr, dtype=torch.float32)
    B = torch.tensor(tok_te, dtype=torch.float32)
    P = torch.tensor(tmp_tr, dtype=torch.float32)
    Q = torch.tensor(tmp_te, dtype=torch.float32)
    Yt = torch.tensor(Y_tr, dtype=torch.float32)
    m = AttnReadout(maxlen=tok_tr.shape[2], n_temporal=tmp_tr.shape[1], n_cls=nC)
    opt = torch.optim.Adam(m.parameters(), lr=1e-3, weight_decay=1e-3)
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    pw = torch.tensor([POS_W] * nC, dtype=torch.float32)
    for ep in range(epochs):
        perm = torch.randperm(len(A))
        for i in range(0, len(perm), 64):
            ii = perm[i:i + 64]
            loss = nn.functional.binary_cross_entropy_with_logits(m(A[ii], P[ii]), Yt[ii], pos_weight=pw)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
        sch.step()
    m.eval()
    with torch.no_grad():
        out = torch.sigmoid(m(B, Q)).numpy()
    return out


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
    from exp_fullband import load_wav_sr
    W = [load_wav_sr(p, 8000) for p in paths]
    T = np.array([temporal(w, n_frames=NF) for w in W], dtype=np.float32)

    net = NetBand(n=N, n_ch=NCH, L=L, seed=1, sr=8000, fmin=100, fmax=3500)
    Fc = np.load(ROOT / "runs" / f"feat_nch{NCH}.npz")["F"]
    d = np.load(ROOT / "runs" / f"feat_mix_nch{NCH}.npz")
    Xtr_m, Ytr_m, Xte_m, Yte_m = d["Xtr"], d["Ytr"], d["Xte"], d["Yte"]
    tr_i, te_i = d["tri"], d["tei"]

    Ctok, maxlen = build_tokens(Fc, net.ch)
    Mtr_tok, _ = build_tokens(Xtr_m[:, :N], net.ch)
    Mte_tok, _ = build_tokens(Xte_m[:, :N], net.ch)
    ftr = fold_of[tr_i[:, 0]]
    fte = fold_of[te_i[:, 0]]
    srcs = [set(np.where(Yte_m[fte == f][i] > 0)[0].tolist())
            for f in range(1, 6) for i in range((fte == f).sum())]

    single, top1, rel_any, rel_both = [], [], [], []
    t0 = time.time()
    for f, (tr, te) in enumerate(folds):
        tok_tr = np.vstack([Ctok[tr], Mtr_tok[ftr == f + 1]])
        tmp_tr = np.vstack([T[tr], Xtr_m[ftr == f + 1][:, N:]])
        Ytr = np.vstack([np.eye(nC, dtype=np.float32)[y[tr]], Ytr_m[ftr == f + 1]])
        out_c = train_eval(tok_tr, tmp_tr, Ytr, Ctok[te], T[te], nC, seed=1000 + f)
        single.append(float(np.mean(out_c.argmax(1) == y[te])))
        out_m = train_eval(tok_tr, tmp_tr, Ytr, Mte_tok[fte == f + 1],
                           Xte_m[fte == f + 1][:, N:], nC, seed=1000 + f)
        s = srcs[int(np.where(fte == f + 1)[0][0]):int(np.where(fte == f + 1)[0][0]) + (fte == f + 1).sum()]
        a1 = out_m.argmax(1)
        top1.append(float(np.mean([a1[i] in s[i] for i in range(len(s))])))
        mx = out_m.max(1, keepdims=True)
        preds = [set(np.where(out_m[i] >= 0.7 * mx[i, 0])[0].tolist()) for i in range(len(out_m))]
        rel_any.append(float(np.mean([len(s[i] & preds[i]) >= 1 for i in range(len(s))])))
        rel_both.append(float(np.mean([s[i] <= preds[i] for i in range(len(s))])))
        print(f"fold {f+1}: 单源 {single[-1]:.3f}  混合top1 {top1[-1]:.3f}  ({time.time()-t0:.0f}s)")

    out = {"single_acc": round(float(np.mean(single)), 4),
           "mix_top1": round(float(np.mean(top1)), 4),
           "mix_rel_any": round(float(np.mean(rel_any)), 4),
           "mix_rel_both": round(float(np.mean(rel_both)), 4),
           "baseline_single": 0.4995, "baseline_mix_top1": 0.4348}
    print(json.dumps(out, ensure_ascii=False, indent=2))
    (ROOT / "runs" / "attention_readout.json").write_text(
        json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print("→ runs/attention_readout.json")


if __name__ == "__main__":
    main()
