"""先回答一个问题：5 秒样本和更长样本能不能混在一起训练？

设计（同一批配对，同时生成 5 秒与 10 秒两个版本）：
  5 秒版 ：两源各取前 5 秒相加        → 40 帧 × 125 ms
  10 秒版：两源各拼到 10 秒后相加      → 40 帧 × 250 ms（压进同样的特征尺寸）

三种训练方式 × 两种评测长度：
  A 只训 5 秒
  B 只训 10 秒
  C 5 秒 + 10 秒混合训

指标：两源全对 / 至少一个 / F1（rel=0.8，与之前一致），另外报平均报数。

用法：python dev/exp_length_mix.py
"""
from __future__ import annotations

import json
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "dev"))
from official_eval import load_esc, official_folds  # noqa: E402
from exp_fullband import NetBand, load_wav_sr  # noqa: E402
from exp_power_features import band_power  # noqa: E402
from exp_mixture_hybrid import metrics  # noqa: E402
from exp_dual_channel import CNN2  # noqa: E402

ESC = ROOT.parent / "audio-cnn" / "data" / "ESC-50-master"
SR, NCH, N, L = 8000, 8, 330, (330 / 1200.0) ** (1 / 3)
POS_W = 20.0
N_PAIR_PER_FOLD = 600          # 每折配对数


def mix_two(a, b):
    n = min(len(a), len(b))
    return a[:n] / (np.sqrt((a[:n] ** 2).mean()) + 1e-9) + \
        b[:n] / (np.sqrt((b[:n] ** 2).mean()) + 1e-9)


def feats(wav, frames=40):
    """8 带 × frames，两个通道（幅度、RMS）。"""
    seg = len(wav) // frames
    amp = np.zeros((frames, NCH), dtype=np.float32)
    rms = np.zeros((frames, NCH), dtype=np.float32)
    from scipy.signal import butter, filtfilt
    freqs = np.geomspace(100, 3500, NCH)
    for c, f0 in enumerate(freqs):
        lo = max(20.0, f0 * 0.7) / (SR / 2)
        hi = min(SR / 2 - 1, f0 * 1.4) / (SR / 2)
        if lo >= hi:
            continue
        bb, aa = butter(2, [lo, hi], btype="band")
        f = filtfilt(bb, aa, wav)
        for t in range(frames):
            s = f[t * seg:(t + 1) * seg]
            if len(s):
                amp[t, c] = np.abs(s).mean()
                rms[t, c] = (s ** 2).mean()
    return np.log1p(amp * 100), np.log1p(rms * 100)


def main() -> None:
    classes, y, fold_of = load_esc()
    folds = official_folds(fold_of)
    nC = len(classes)
    import csv
    rows = list(csv.DictReader(open(ESC / "meta" / "esc50.csv", encoding="utf-8")))
    by = defaultdict(list)
    for r in rows:
        by[r["category"]].append(ESC / "audio" / r["filename"])
    paths = [p for c in classes for p in by[c]]
    W = [load_wav_sr(p, SR) for p in paths]

    cache = ROOT / "runs" / "lenmix_feats600.npz"
    if cache.exists():
        d = np.load(cache)
        A5, R5, A10, R10, YY, FF, GG = (d["A5"], d["R5"], d["A10"], d["R10"],
                                        d["Y"], d["fold"], d["grp"])
        print(f"复用特征 {A5.shape}")
    else:
        rng = np.random.default_rng(7)
        A5, R5, A10, R10, YY, FF, GG = [], [], [], [], [], [], []
        t0 = time.time()
        for f, (tr, te) in enumerate(folds):
            for gi, group in enumerate((tr, te)):
                perm = rng.permutation(len(group))
                made = 0
                for k in range(0, len(perm) - 1, 2):
                    i, j = group[perm[k]], group[perm[k + 1]]
                    if y[i] == y[j]:
                        continue
                    w5 = mix_two(W[i][:5 * SR], W[j][:5 * SR])
                    wi = np.tile(W[i], 2)[:10 * SR]
                    wj = np.tile(W[j], 2)[:10 * SR]
                    w10 = mix_two(wi, wj)
                    a5, r5 = feats(w5, 40)
                    a10, r10 = feats(w10, 40)
                    A5.append(a5); R5.append(r5); A10.append(a10); R10.append(r10)
                    lab = np.zeros(nC, dtype=np.float32); lab[[y[i], y[j]]] = 1
                    YY.append(lab); FF.append(f + 1); GG.append(gi)
                    made += 1
                    if made >= N_PAIR_PER_FOLD:
                        break
            print(f"  fold {f+1} 完成 ({time.time()-t0:.0f}s)", flush=True)
        A5, R5 = np.array(A5), np.array(R5)
        A10, R10 = np.array(A10), np.array(R10)
        YY, FF, GG = np.array(YY), np.array(FF), np.array(GG)
        np.savez_compressed(cache, A5=A5, R5=R5, A10=A10, R10=R10, Y=YY, fold=FF, grp=GG)
    print(f"配对 {len(YY)} 个（每折训练组/测试组各 {N_PAIR_PER_FOLD}）")

    clean_a = np.load(ROOT / "runs" / "feat_energy8.npy")          # 5 秒干净
    clean_r = np.load(ROOT / "runs" / "power_mix.npz")["Ec"]

    def stack(A, R):
        return np.stack([A, R], 1)                                  # (S,2,40,8)

    X5, X10 = stack(A5, R5), stack(A10, R10)
    C5 = stack(clean_a, clean_r)

    def train_eval(train_set, test_set):
        """train_set/test_set: '5' 或 '10' 的列表"""
        P = []
        for f, (tr, te) in enumerate(folds):
            Ef, Yf = [C5[tr]], [np.eye(nC, dtype=np.float32)[y[tr]]]
            for s in train_set:
                idx = np.where((FF == f + 1) & (GG == 0))[0]
                Ef.append((X5 if s == "5" else X10)[idx])
                Yf.append(YY[idx])
            E = np.concatenate(Ef, 0)
            Y = np.concatenate(Yf, 0)
            X = torch.tensor(E, dtype=torch.float32)
            mu, sd = X.mean((0, 2, 3), keepdim=True), X.std((0, 2, 3), keepdim=True) + 1e-6
            A = ((X - mu) / sd).permute(0, 1, 3, 2)
            Ytt = torch.tensor(Y)
            torch.manual_seed(4000 + f)
            m = CNN2(nC, 2)
            opt = torch.optim.Adam(m.parameters(), lr=1e-3, weight_decay=1e-4)
            sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=30)
            pw = torch.tensor([POS_W] * nC)
            for ep in range(30):
                perm = torch.randperm(len(A))
                for i in range(0, len(perm), 64):
                    ii = perm[i:i + 64]
                    loss = nn.functional.binary_cross_entropy_with_logits(m(A[ii]), Ytt[ii], pos_weight=pw)
                    opt.zero_grad(set_to_none=True)
                    loss.backward()
                    opt.step()
                sch.step()
            m.eval()
            res = {}
            for s in test_set:
                idx = np.where((FF == f + 1) & (GG == 1))[0]
                E_te = (X5 if s == "5" else X10)[idx]
                Xt = torch.tensor(E_te, dtype=torch.float32)
                Xt = ((Xt - mu) / sd).permute(0, 1, 3, 2)
                with torch.no_grad():
                    res[s] = torch.sigmoid(m(Xt)).numpy()
            P.append((res, [set(np.where(YY[k] > 0)[0].tolist())
                            for k in np.where((FF == f + 1) & (GG == 1))[0]]))
        out = {}
        for s in test_set:
            preds = np.vstack([p[0][s] for p in P])
            srcs = [x for p in P for x in p[1]]
            mx = preds.max(1, keepdims=True)
            ps = [set(np.where(preds[i] >= 0.8 * mx[i, 0])[0].tolist()) for i in range(len(preds))]
            b, a, f1, sz = metrics(srcs, ps)
            out[s] = {"both": round(b, 3), "any": round(a, 3), "f1": round(f1, 3), "set": round(sz, 2)}
        return out

    out = {}
    t0 = time.time()
    for name, tr_set in (("A 只训 5 秒", ["5"]), ("B 只训 10 秒", ["10"]),
                         ("C 混训 5+10", ["5", "10"])):
        r = train_eval(tr_set, ["5", "10"])
        out[name] = r
        print(f"{name}:  测 5 秒 → 全对 {r['5']['both']:.3f} 报 {r['5']['set']:.1f} 个  |  "
              f"测 10 秒 → 全对 {r['10']['both']:.3f} 报 {r['10']['set']:.1f} 个  ({time.time()-t0:.0f}s)")
    (ROOT / "runs" / "length_mix.json").write_text(
        json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print("\n→ runs/length_mix.json")


if __name__ == "__main__":
    main()
