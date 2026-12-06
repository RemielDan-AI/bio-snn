"""混合任务在「混合系统（CNN + SNN 双分支）」上的成绩，重点看**两个源全对**的比例。

配对严格按折生成，避免泄漏：
  对每一折 f：训练对从 **训练折** 内采样（不含 fold f）；测试对从 **测试折** 内采样。
特征：8×40 能量图（CNN 分支） + 330 计数 + 48 时间（MLP 分支）
读出：多标签 BCE + pos_weight=20，解码用相对阈值 rel。

用法：python dev/exp_mixture_hybrid.py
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
from exp_fullband import NetBand, load_wav_sr  # noqa: E402
from exp_fast_stdp import FastSTDPNet, NF, FIELD  # noqa: E402
from run_eval import load_temporal  # noqa: E402

ESC = ROOT.parent / "audio-cnn" / "data" / "ESC-50-master"
SR, NCH, N, L = 8000, 8, 330, (330 / 1200.0) ** (1 / 3)
DG, SG, AP, AM, TAU = 2.0, 1.0, 0.4, 0.2, 2.4
POS_W = 20.0


def mix_two(a, b):
    n = min(len(a), len(b))
    return a[:n] / (np.sqrt((a[:n] ** 2).mean()) + 1e-9) + \
        b[:n] / (np.sqrt((b[:n] ** 2).mean()) + 1e-9)


def snn_counts(net_in, net, wav):
    env = net_in.band_energy(wav)
    w = net.w_base.copy()
    V = np.zeros(net.n)
    pd = np.zeros(net.n)
    prev = np.zeros(net.n, dtype=bool)
    tp = np.zeros(net.n, np.float32)
    tq = np.zeros(net.n, np.float32)
    d = float(np.exp(-1.0 / TAU))
    c = np.zeros(net.n, int)
    for t in range(NF):
        drive = env[t][net.ch]
        for _ in range(30):
            V0 = V.copy()
            act = prev[net.pre].astype(np.float32)
            syn = np.bincount(net.post, weights=w * act * net.sg, minlength=net.n)
            fld = FIELD * np.bincount(net.f_to, weights=pd[net.f_from] * net.f_decay,
                                      minlength=net.n) if len(net.f_to) else np.zeros(net.n)
            V += (1.0 / net.tau_m) * (drive * DG + syn * SG + fld - V) - 0.01
            spk = V > 2.0
            V[spk] = 0.0
            pd[:] = np.abs(V - V0)
            c += spk.astype(int)
            sf = spk.astype(np.float32)
            w += AP * sf[net.post] * tp[net.pre]
            w -= AM * sf[net.pre] * tq[net.post]
            np.clip(w, 0.05, 8.0, out=w)
            tp = d * tp + sf
            tq = d * tq + sf
            prev = spk
    return c


class Hybrid(nn.Module):
    def __init__(self, n_snn=378, n_cls=50):
        super().__init__()
        self.cnn = nn.Sequential(
            nn.Conv2d(1, 16, 3, padding=1), nn.BatchNorm2d(16), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(16, 32, 3, padding=1), nn.BatchNorm2d(32), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(32, 64, 3, padding=1), nn.BatchNorm2d(64), nn.ReLU(),
            nn.AdaptiveAvgPool2d(1), nn.Flatten())
        self.mlp = nn.Sequential(nn.Linear(n_snn, 256), nn.ReLU(), nn.Dropout(0.3))
        self.head = nn.Sequential(nn.Linear(64 + 256, 256), nn.ReLU(), nn.Dropout(0.3),
                                  nn.Linear(256, n_cls))

    def forward(self, e, x):
        return self.head(torch.cat([self.cnn(e), self.mlp(x)], 1))


def metrics(srcs, preds):
    both = float(np.mean([s <= p for s, p in zip(srcs, preds)]))
    anyr = float(np.mean([len(s & p) >= 1 for s, p in zip(srcs, preds)]))
    tp = sum(len(s & p) for s, p in zip(srcs, preds))
    fp = sum(len(p - s) for s, p in zip(srcs, preds))
    fn = sum(len(s - p) for s, p in zip(srcs, preds))
    return both, anyr, 2 * tp / max(2 * tp + fp + fn, 1), float(np.mean([len(p) for p in preds]))


def main() -> None:
    classes, y, fold_of = load_esc()
    folds = official_folds(fold_of)
    nC = len(classes)
    import csv
    rows = list(csv.DictReader(open(ESC / "meta" / "esc50.csv", encoding="utf-8")))
    by = {}
    for r in rows:
        by.setdefault(r["category"], []).append(ESC / "audio" / r["filename"])
    paths = [p for c in classes for p in by[c]]
    W = [load_wav_sr(p, SR) for p in paths]
    temporal = load_temporal(ESC)["temporal_feats"]
    T = np.array([temporal(w, n_frames=NF) for w in W], dtype=np.float32)
    Xc = np.load(ROOT / "runs" / "feat_nch8.npz")["F"]
    Xs_clean = np.hstack([Xc, T]).astype(np.float32)
    Emap_clean = np.load(ROOT / "runs" / "feat_energy8.npy")  # (2000,40,8)

    net_in = NetBand(n=N, n_ch=NCH, L=L, seed=1, sr=SR, fmin=100, fmax=3500)
    net = FastSTDPNet(n=N, n_ch=NCH, L=L, seed=1, a_plus=AP)

    cache = ROOT / "runs" / "mix_hybrid_folds.npz"
    if cache.exists():
        d = np.load(cache)
        Emix, Xmix, Ymix, pair_fold = d["E"], d["X"], d["Y"], d["fold"]
        print(f"复用混合特征 {Emix.shape}")
    else:
        rng = np.random.default_rng(5)
        E_list, X_list, Y_list, F_list = [], [], [], []
        t0 = time.time()
        for f, (tr, te) in enumerate(folds):
            for group in (tr, te):
                perm = rng.permutation(len(group))
                for a in range(0, len(perm) - 1, 2):
                    i, j = group[perm[a]], group[perm[a + 1]]
                    if y[i] == y[j]:
                        continue
                    x = mix_two(W[i], W[j])
                    E_list.append(net_in.band_energy(x))
                    X_list.append(np.concatenate([snn_counts(net_in, net, x), temporal(x, n_frames=NF)]))
                    lab = np.zeros(nC, dtype=np.float32)
                    lab[[y[i], y[j]]] = 1
                    Y_list.append(lab)
                    F_list.append(f + 1)
            print(f"  fold {f+1} 完成 ({time.time()-t0:.0f}s)")
        Emix = np.array(E_list, dtype=np.float32)
        Xmix = np.array(X_list, dtype=np.float32)
        Ymix = np.array(Y_list, dtype=np.float32)
        pair_fold = np.array(F_list)
        np.savez_compressed(cache, E=Emix, X=Xmix, Y=Ymix, fold=pair_fold)

    # 约定：fold 值 f 的「训练对」与「测试对」都记在 f 下；用 group 标记区分
    # 这里简化：一半是训练组、一半是测试组（按生成顺序：先 tr 后 te）
    n_test_each = []
    idx_test, idx_train = [], []
    for f in range(1, 6):
        ids = np.where(pair_fold == f)[0]
        half = len(ids) // 2
        idx_train.extend(ids[:half].tolist())
        idx_test.extend(ids[half:].tolist())
    idx_train = np.array(idx_train)
    idx_test = np.array(idx_test)

    preds_all = np.zeros((len(idx_test), nC), dtype=np.float32)
    srcs = []
    t0 = time.time()
    for f, (tr, te) in enumerate(folds):
        use_tr = idx_train[pair_fold[idx_train] == f + 1]
        use_te = idx_test[pair_fold[idx_test] == f + 1]
        Et = np.vstack([Emap_clean[tr], Emix[use_tr]])
        Xt = np.vstack([Xs_clean[tr], Xmix[use_tr]])
        Yt = np.vstack([np.eye(nC, dtype=np.float32)[y[tr]], Ymix[use_tr]])
        em, es = Et.mean(), Et.std()
        sm, ss = Xt.mean(0), Xt.std(0) + 1e-6
        Em = torch.tensor((Et - em) / (es + 1e-6)).permute(0, 2, 1).unsqueeze(1)
        Xn = torch.tensor((Xt - sm) / ss, dtype=torch.float32)
        Ytt = torch.tensor(Yt)
        torch.manual_seed(1000 + f)
        m = Hybrid(Xt.shape[1], nC)
        opt = torch.optim.Adam(m.parameters(), lr=1e-3, weight_decay=1e-4)
        sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=30)
        pw = torch.tensor([POS_W] * nC)
        for ep in range(30):
            perm = torch.randperm(len(Em))
            for i in range(0, len(perm), 64):
                ii = perm[i:i + 64]
                loss = nn.functional.binary_cross_entropy_with_logits(m(Em[ii], Xn[ii]), Ytt[ii],
                                                                     pos_weight=pw)
                opt.zero_grad(set_to_none=True)
                loss.backward()
                opt.step()
            sch.step()
        m.eval()
        Et_te = torch.tensor((Emix[use_te] - em) / (es + 1e-6)).permute(0, 2, 1).unsqueeze(1)
        Xt_te = torch.tensor((Xmix[use_te] - sm) / ss, dtype=torch.float32)
        with torch.no_grad():
            preds_all[use_te - use_te[0] if False else np.arange(len(use_te))] = \
                torch.sigmoid(m(Et_te, Xt_te)).numpy()
        srcs.extend([set(np.where(Ymix[k] > 0)[0].tolist()) for k in use_te])
    print(f"（训练+推理 {time.time()-t0:.0f}s，测试对 {len(srcs)} 个）")

    out = {}
    mx = preds_all.max(1, keepdims=True)
    for rel in (0.4, 0.5, 0.6, 0.7, 0.8):
        preds = [set(np.where(preds_all[i] >= rel * mx[i, 0])[0].tolist())
                 for i in range(len(preds_all))]
        b, a, f1, sz = metrics(srcs, preds)
        out[f"rel{rel}"] = {"both": round(b, 3), "any": round(a, 3),
                            "f1": round(f1, 3), "set_size": round(sz, 2)}
        print(f"rel={rel:.1f}  全对 {b:.3f}  至少一个 {a:.3f}  F1 {f1:.3f}  平均报 {sz:.2f} 个")
    top1 = preds_all.argmax(1)
    t1 = float(np.mean([top1[i] in srcs[i] for i in range(len(srcs))]))
    out["top1_in_sources"] = round(t1, 3)
    print(f"第一输出属于两源之一：{t1:.3f}")

    (ROOT / "runs" / "mixture_hybrid.json").write_text(
        json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print("\n→ runs/mixture_hybrid.json")


if __name__ == "__main__":
    main()
