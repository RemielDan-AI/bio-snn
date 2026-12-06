"""双时间尺度 + 保留瞬态：CNN 现在用 AdaptiveAvgPool 把时间压平了，瞬态信息被平均掉。

三个变体（都在双通道基础上）：
  A 基线：      2 通道（amp, rms）+ 平均池化
  B 保留瞬态：  2 通道 + **平均池化 ⊕ 最大池化**（max 保留瞬时峰值）
  C 双时间尺度：4 通道（amp, rms, amp 的 1 秒平滑, rms 的 1 秒平滑）+ 平均⊕最大池化

评测：单源（官方 5 折）+ 混合任务（both / any / F1）。
「狗叫 + 雨声」这类「持续源 + 瞬态源」组合专门看一遍。

用法：python dev/exp_dual_timescale.py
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
from exp_mixture_hybrid import metrics  # noqa: E402

ESC = ROOT.parent / "audio-cnn" / "data" / "ESC-50-master"


def smooth(x, k=8):
    """沿时间轴（第 2 维）做 k 帧盒式平滑，keepdims。"""
    if k <= 1:
        return x
    pad = k // 2
    xp = np.pad(x, ((0, 0), (pad, pad), (0, 0)), mode="edge")
    c = np.cumsum(xp, axis=1)
    out = (c[:, k:] - c[:, :-k]) / k
    return out[:, : x.shape[1], :]


class CNNX(nn.Module):
    def __init__(self, n_ch=2, n_cls=50, use_max=True):
        super().__init__()
        self.use_max = use_max
        self.f = nn.Sequential(
            nn.Conv2d(n_ch, 32, 3, padding=1), nn.BatchNorm2d(32), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(32, 64, 3, padding=1), nn.BatchNorm2d(64), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(64, 128, 3, padding=1), nn.BatchNorm2d(128), nn.ReLU())
        self.avg = nn.AdaptiveAvgPool2d(1)
        self.mx = nn.AdaptiveMaxPool2d(1)
        feat = 128 * (2 if use_max else 1)
        self.h = nn.Sequential(nn.Dropout(0.3), nn.Linear(feat, n_cls))

    def forward(self, x):
        z = self.f(x)
        a = self.avg(z).flatten(1)
        if self.use_max:
            return self.h(torch.cat([a, self.mx(z).flatten(1)], 1))
        return self.h(a)


def build_X(Ea, Er, kind):
    """返回 (S, C, 8, 40) 的张量素材（未归一化）。"""
    if kind == "A":
        return np.stack([Ea, Er], 1)                       # (S,2,40,8)
    if kind == "B":
        return np.stack([Ea, Er], 1)
    if kind == "C":
        return np.stack([Ea, Er, smooth(Ea), smooth(Er)], 1)
    raise ValueError(kind)


def run(kind, Ea_c, Er_c, Ea_tr, Er_tr, Ea_te, Er_te, y, folds, nC, tri, tei, fold_of, epochs=40):
    c = build_X(Ea_c, Er_c, kind)            # 干净 (S, C, 40, 8)
    m_tr = build_X(Ea_tr, Er_tr, kind)       # 混合训练对
    m_te = build_X(Ea_te, Er_te, kind)       # 混合测试对
    nc = c.shape[1]
    use_max = kind != "A"
    # 单源
    accs = []
    for f, (tr, te) in enumerate(folds):
        X = torch.tensor(c[tr], dtype=torch.float32)
        mu, sd = X.mean((0, 2, 3), keepdim=True), X.std((0, 2, 3), keepdim=True) + 1e-6
        X = ((X - mu) / sd).permute(0, 1, 3, 2)
        Xt = torch.tensor(c[te], dtype=torch.float32)
        Xt = ((Xt - mu) / sd).permute(0, 1, 3, 2)
        torch.manual_seed(1000 + f)
        model = CNNX(nc, nC, use_max)
        opt = torch.optim.Adam(model.parameters(), lr=1e-3, weight_decay=1e-4)
        sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
        lf = nn.CrossEntropyLoss(label_smoothing=0.05)
        yt = torch.tensor(y[tr])
        for ep in range(epochs):
            perm = torch.randperm(len(X))
            for i in range(0, len(perm), 64):
                ii = perm[i:i + 64]
                loss = lf(model(X[ii]), yt[ii])
                opt.zero_grad(set_to_none=True)
                loss.backward()
                opt.step()
            sch.step()
        model.eval()
        with torch.no_grad():
            pr = model(Xt).argmax(1).numpy()
        accs.append(float(np.mean(pr == y[te])))
    single = float(np.mean(accs))

    # 混合（多标签）
    P = []
    for f, (tr, te) in enumerate(folds):
        use_tr = np.where(fold_of[tri[:, 0]] == f + 1)[0]
        use_te = np.where(fold_of[tei[:, 0]] == f + 1)[0]
        Ec = np.concatenate([c[tr], m_tr[use_tr]], 0)
        Yt = np.vstack([np.eye(nC, dtype=np.float32)[y[tr]],
                        np.clip(np.eye(nC, dtype=np.float32)[[y[tri[k, 0]] for k in use_tr]]
                                + np.eye(nC, dtype=np.float32)[[y[tri[k, 1]] for k in use_tr]], 0, 1)])
        X = torch.tensor(Ec, dtype=torch.float32)
        mu, sd = X.mean((0, 2, 3), keepdim=True), X.std((0, 2, 3), keepdim=True) + 1e-6
        X = ((X - mu) / sd).permute(0, 1, 3, 2)
        Xt = torch.tensor(m_te[use_te], dtype=torch.float32)
        Xt = ((Xt - mu) / sd).permute(0, 1, 3, 2)
        torch.manual_seed(2000 + f)
        model = CNNX(nc, nC, use_max)
        opt = torch.optim.Adam(model.parameters(), lr=1e-3, weight_decay=1e-4)
        sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
        pw = torch.tensor([20.0] * nC)
        Ytt = torch.tensor(Yt)
        for ep in range(epochs):
            perm = torch.randperm(len(X))
            for i in range(0, len(perm), 64):
                ii = perm[i:i + 64]
                loss = nn.functional.binary_cross_entropy_with_logits(model(X[ii]), Ytt[ii], pos_weight=pw)
                opt.zero_grad(set_to_none=True)
                loss.backward()
                opt.step()
            sch.step()
        model.eval()
        with torch.no_grad():
            P.append(torch.sigmoid(model(Xt)).numpy())
    preds = np.vstack(P)
    srcs = [set([y[i], y[j]]) for i, j in tei]
    mx = preds.max(1, keepdims=True)
    res = {}
    for rel in (0.6, 0.7, 0.8):
        ps = [set(np.where(preds[i] >= rel * mx[i, 0])[0].tolist()) for i in range(len(preds))]
        b, a, f1, sz = metrics(srcs, ps)
        res[f"rel{rel}"] = {"both": round(b, 3), "any": round(a, 3),
                            "f1": round(f1, 3), "set": round(sz, 2)}
    return single, res


def main() -> None:
    classes, y, fold_of = load_esc()
    folds = official_folds(fold_of)
    nC = len(classes)
    Ea_c = np.load(ROOT / "runs" / "feat_energy8.npy")
    Er_c = np.load(ROOT / "runs" / "power_mix.npz")["Ec"]
    _am = np.load(ROOT / "runs" / "amp_mix_tri.npz")
    _pm = np.load(ROOT / "runs" / "power_mix.npz")
    Ea_tr, Ea_te = _am["Etr"], _am["Ete"]
    Er_tr, Er_te = _pm["Etr"], _pm["Ete"]
    fm = np.load(ROOT / "runs" / "feat_mix_nch8.npz")
    tri, tei = fm["tri"], fm["tei"]

    out = {}
    t0 = time.time()
    for kind, name in (("A", "基线(2ch,平均池化)"), ("B", "2ch+平均⊕最大池化"),
                       ("C", "4ch 双时间尺度+平均⊕最大")):
        single, res = run(kind, Ea_c, Er_c, Ea_tr, Er_tr, Ea_te, Er_te, y, folds, nC, tri, tei, fold_of)
        out[name] = {"single": round(single, 4), "mixture": res}
        print(f"{name:26s} 单源 {single:.3f} | "
              f"混合 rel0.8 报{res['rel0.8']['set']:.1f}个 全对 {res['rel0.8']['both']:.3f} "
              f"至少一个 {res['rel0.8']['any']:.3f} F1 {res['rel0.8']['f1']:.3f}  ({time.time()-t0:.0f}s)")
    (ROOT / "runs" / "dual_timescale.json").write_text(
        json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print("\n→ runs/dual_timescale.json")


if __name__ == "__main__":
    main()
