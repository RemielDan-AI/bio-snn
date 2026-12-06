"""混合任务（主线）：官方 5 折下的多标签训练与评测。

做法：
  训练集 = 训练折的干净片段（标签 1 个）+ 训练折内的等 RMS 配对（标签 2 个）
  读出   = 多标签 BCE（每个类独立 sigmoid）
  解码   = 相对阈值 rel：报所有 p ≥ 0.6 × max(p) 的类（不知道源数量时最稳）
  测试集 = 测试折的干净片段（单源准确率）+ 测试折配对（混合指标）

对比三档：
  A clean+CE      : 只训干净、softmax argmax（当前基线）
  B clean+BCE     : 只训干净、多标签 BCE（隔离「读出换成多标签」的影响）
  C clean+mix+BCE : 干净 + 混合一起训（完整方案）

混合指标：两源全中 / 至少一个 / 预测集合大小 / 微平均 F1

用法：python dev/exp_mixture_train_official.py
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
from exp_fast_stdp import FastSTDPNet, load_wav, NF  # noqa: E402
from exp_stdp_window import run as run_stdp  # noqa: E402

ESC = ROOT.parent / "audio-cnn" / "data" / "ESC-50-master"
N, L = 330, (330 / 1200.0) ** (1 / 3)
DG, SG, AP, AM = 2.0, 1.0, 0.4, 0.2
REL = 0.6


def mix_two(a, b):
    n = min(len(a), len(b))
    x = a[:n] / (np.sqrt((a[:n] ** 2).mean()) + 1e-9) + \
        b[:n] / (np.sqrt((b[:n] ** 2).mean()) + 1e-9)
    return x


def featurize(net, temporal, wavs):
    return np.array([np.concatenate([run_stdp(net, w, DG, SG, AP, AM)[0],
                                     temporal(w, n_frames=NF)]) for w in wavs],
                    dtype=np.float32)


def train_bce(X, Y, nC, epochs=150, seed=1000):
    torch.manual_seed(seed)
    mu, sd = X.mean(0), X.std(0) + 1e-6
    A = torch.tensor((X - mu) / sd, dtype=torch.float32)
    Yt = torch.tensor(Y, dtype=torch.float32)
    m = nn.Sequential(nn.Linear(A.shape[1], 512), nn.ReLU(), nn.Dropout(0.3),
                      nn.Linear(512, nC))
    opt = torch.optim.Adam(m.parameters(), lr=1e-3, weight_decay=1e-3)
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    lf = nn.BCEWithLogitsLoss()
    for ep in range(epochs):
        perm = torch.randperm(len(A))
        for i in range(0, len(perm), 128):
            ii = perm[i:i + 128]
            loss = lf(m(A[ii]), Yt[ii])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
        sch.step()
    m.eval()
    return m, mu, sd


def train_ce(X, y, nC, epochs=150, seed=1000):
    torch.manual_seed(seed)
    mu, sd = X.mean(0), X.std(0) + 1e-6
    A = torch.tensor((X - mu) / sd, dtype=torch.float32)
    yt = torch.tensor(y)
    m = nn.Sequential(nn.Linear(A.shape[1], 512), nn.ReLU(), nn.Dropout(0.3),
                      nn.Linear(512, nC))
    opt = torch.optim.Adam(m.parameters(), lr=1e-3, weight_decay=1e-3)
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    lf = nn.CrossEntropyLoss()
    for ep in range(epochs):
        perm = torch.randperm(len(A))
        for i in range(0, len(perm), 128):
            ii = perm[i:i + 128]
            loss = lf(m(A[ii]), yt[ii])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
        sch.step()
    m.eval()
    return m, mu, sd


def decode_sets(P, rel=REL):
    out = []
    mx = P.max(1, keepdims=True)
    for i in range(len(P)):
        out.append(set(np.where(P[i] >= rel * mx[i, 0])[0].tolist()))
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
    W = [load_wav(p) for p in paths]
    temporal = load_temporal(ESC)["temporal_feats"]
    net = FastSTDPNet(n=N, L=L, a_plus=AP)
    Xclean = np.load(ROOT / "runs" / "feat_best330.npz")["X"]

    cache = ROOT / "runs" / "feat_mixture_pairs.npz"
    if cache.exists():
        d = np.load(cache, allow_pickle=True)
        Xtr_mix, Ytr_mix, tr_pair_idx = d["Xtr"], d["Ytr"], d["tri"]
        Xte_mix, Yte_mix, te_pair_idx = d["Xte"], d["Yte"], d["tei"]
        print(f"复用混合特征 train {Xtr_mix.shape} / test {Xte_mix.shape}")
    else:
        rng = np.random.default_rng(5)
        Xtr_mix, Ytr_mix, tr_pair_idx = [], [], []
        Xte_mix, Yte_mix, te_pair_idx = [], [], []
        t0 = time.time()
        for f, (tr, te) in enumerate(folds):
            # 训练折内配对（同折，避免跨折泄漏）
            perm = rng.permutation(len(tr))
            for a in range(0, len(perm) - 1, 2):
                i, j = tr[perm[a]], tr[perm[a + 1]]
                if y[i] == y[j]:
                    continue
                x = mix_two(W[i], W[j])
                Xtr_mix.append(np.concatenate([run_stdp(net, x, DG, SG, AP, AM)[0],
                                               temporal(x, n_frames=NF)]))
                Ytr_mix.append(np.eye(nC, dtype=np.float32)[[y[i], y[j]]].sum(0))
                tr_pair_idx.append((i, j))
            # 测试折配对
            perm = rng.permutation(len(te))
            for a in range(0, len(perm) - 1, 2):
                i, j = te[perm[a]], te[perm[a + 1]]
                if y[i] == y[j]:
                    continue
                x = mix_two(W[i], W[j])
                Xte_mix.append(np.concatenate([run_stdp(net, x, DG, SG, AP, AM)[0],
                                               temporal(x, n_frames=NF)]))
                Yte_mix.append(np.eye(nC, dtype=np.float32)[[y[i], y[j]]].sum(0))
                te_pair_idx.append((i, j))
            print(f"  fold {f+1} 混合特征完成 ({time.time()-t0:.0f}s)")
        Xtr_mix = np.array(Xtr_mix, dtype=np.float32)
        Ytr_mix = np.array(Ytr_mix, dtype=np.float32)
        Xte_mix = np.array(Xte_mix, dtype=np.float32)
        Yte_mix = np.array(Yte_mix, dtype=np.float32)
        tr_pair_idx = np.array(tr_pair_idx)
        te_pair_idx = np.array(te_pair_idx)
        np.savez_compressed(cache, Xtr=Xtr_mix, Ytr=Ytr_mix, Xte=Xte_mix, Yte=Yte_mix,
                            tri=tr_pair_idx, tei=te_pair_idx)

    # 每折的切片：用折内配对索引反推属于哪一折
    fold_of_pair_tr = fold_of[tr_pair_idx[:, 0]]
    fold_of_pair_te = fold_of[te_pair_idx[:, 0]]

    results = {}
    t0 = time.time()
    for name in ("A clean+CE", "B clean+BCE", "C clean+mix+BCE"):
        single, both, anyr, setsz, f1s = [], [], [], [], []
        for f, (tr, te) in enumerate(folds):
            if name == "A clean+CE":
                m, mu, sd = train_ce(Xclean[tr], y[tr], nC, seed=1000 + f)
                with torch.no_grad():
                    pr = m(torch.tensor((Xclean[te] - mu) / sd, dtype=torch.float32)).numpy()
                    pm = m(torch.tensor((Xte_mix[fold_of_pair_te == f + 1] - mu) / sd,
                                        dtype=torch.float32)).numpy()
                single.append(float(np.mean(pr.argmax(1) == y[te])))
                pred_sets = [set(np.argsort(-pm[i])[:2]) for i in range(len(pm))]
            else:
                Xtr = Xclean[tr] if name == "B clean+BCE" else \
                    np.vstack([Xclean[tr], Xtr_mix[fold_of_pair_tr == f + 1]])
                Ytr = (np.eye(nC, dtype=np.float32)[y[tr]] if name == "B clean+BCE" else
                       np.vstack([np.eye(nC, dtype=np.float32)[y[tr]],
                                  Ytr_mix[fold_of_pair_tr == f + 1]]))
                m, mu, sd = train_bce(Xtr, Ytr, nC, seed=1000 + f)
                with torch.no_grad():
                    pm = torch.sigmoid(m(torch.tensor(
                        (Xte_mix[fold_of_pair_te == f + 1] - mu) / sd,
                        dtype=torch.float32))).numpy()
                    ps = torch.sigmoid(m(torch.tensor((Xclean[te] - mu) / sd,
                                                      dtype=torch.float32))).numpy()
                single.append(float(np.mean(ps.argmax(1) == y[te])))
                pred_sets = decode_sets(pm)
            Yt = Yte_mix[fold_of_pair_te == f + 1]
            srcs = [set(np.where(Yt[i] > 0)[0].tolist()) for i in range(len(Yt))]
            both.append(float(np.mean([srcs[i] <= pred_sets[i] for i in range(len(srcs))])))
            anyr.append(float(np.mean([len(srcs[i] & pred_sets[i]) >= 1 for i in range(len(srcs))])))
            setsz.append(float(np.mean([len(s) for s in pred_sets])))
            tp = sum(len(srcs[i] & pred_sets[i]) for i in range(len(srcs)))
            fp = sum(len(pred_sets[i] - srcs[i]) for i in range(len(srcs)))
            fn = sum(len(srcs[i] - pred_sets[i]) for i in range(len(srcs)))
            f1s.append(2 * tp / max(2 * tp + fp + fn, 1))
        results[name] = {"single_acc": round(float(np.mean(single)), 4),
                         "mix_both": round(float(np.mean(both)), 4),
                         "mix_any": round(float(np.mean(anyr)), 4),
                         "mix_set_size": round(float(np.mean(setsz)), 2),
                         "mix_f1": round(float(np.mean(f1s)), 4)}
        r = results[name]
        print(f"{name:16s} 单源 {r['single_acc']:.3f}  混合全中 {r['mix_both']:.3f}  "
              f"至少一个 {r['mix_any']:.3f}  集合大小 {r['mix_set_size']:.2f}  F1 {r['mix_f1']:.3f}")
    print(f"（总耗时 {(time.time()-t0)/60:.1f} 分钟）")

    (ROOT / "runs" / "mixture_train_official.json").write_text(
        json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
    print("\n→ runs/mixture_train_official.json")


if __name__ == "__main__":
    main()
