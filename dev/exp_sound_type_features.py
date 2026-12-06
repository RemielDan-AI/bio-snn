"""把「声音类型」信息真的用起来，看是否提升。

两种用法：
  A 单源：378 维特征 + 6 个类型统计量 → MLP（对照：只有 378 维）
  B 混合：2 通道能量图 + 1 个逐帧「突发性」通道 → CNN（对照：2 通道）

类型统计量（整段）：峰值因子、谱平坦度、包络峰度、自相关峰、慢调制深度、波形基频强度
逐帧突发性：该帧 8 带能量在时间上的局部峰值因子（帧内尖峰程度）

用法：python dev/exp_sound_type_features.py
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
from official_eval import load_esc, official_folds, eval_both  # noqa: E402
from exp_fullband import load_wav_sr  # noqa: E402
from exp_dual_channel import CNN2  # noqa: E402

ESC = ROOT.parent / "audio-cnn" / "data" / "ESC-50-master"
SR = 8000


def type_stats(wav):
    x = wav / (np.abs(wav).max() + 1e-9)
    rms = np.sqrt((x ** 2).mean()) + 1e-9
    crest = float(np.abs(x).max() / rms)
    spec = np.abs(np.fft.rfft(x * np.hanning(len(x)))) ** 2 + 1e-12
    flat = float(np.exp(np.mean(np.log(spec))) / np.mean(spec))
    hop = int(0.01 * SR)
    n = len(x) // hop
    env = np.array([np.abs(x[i * hop:(i + 1) * hop]).mean() for i in range(n)]) + 1e-9
    env = env / env.mean()
    kurt = float(((env - env.mean()) ** 4).mean() / (env.std() ** 4 + 1e-9))
    e = env - env.mean()
    ac = np.correlate(e, e, "full")[len(e) - 1:]
    ac = ac / (ac[0] + 1e-9)
    ac_peak = float(ac[2:min(50, len(ac))].max())
    k = max(1, int(0.5 / 0.01))
    slow = np.convolve(env, np.ones(k) / k, mode="same")
    mod = float(slow.std() / (slow.mean() + 1e-9))
    # 波形自相关（基频）
    xc = x - x.mean()
    wac = np.correlate(xc, xc, "full")[len(xc) - 1:]
    wac = wac / (wac[0] + 1e-9)
    lo = int(SR / 400)
    hi = int(SR / 80)
    f0 = float(wac[lo:hi].max()) if hi > lo else 0.0
    return np.array([crest, flat, kurt, ac_peak, mod, f0], dtype=np.float32)


def frame_spikiness(wav, frames=40, nch=8):
    """每帧 8 带能量的「帧内尖峰程度」：用相邻 3 帧均值做基准。"""
    from scipy.signal import butter, filtfilt
    freqs = np.geomspace(100, 3500, nch)
    seg = len(wav) // frames
    rms = np.zeros((frames, nch), dtype=np.float32)
    for c, f0 in enumerate(freqs):
        lo = max(20.0, f0 * 0.7) / (SR / 2)
        hi = min(SR / 2 - 1, f0 * 1.4) / (SR / 2)
        if lo >= hi:
            continue
        b, a = butter(2, [lo, hi], btype="band")
        f = filtfilt(b, a, wav)
        for t in range(frames):
            s = f[t * seg:(t + 1) * seg]
            if len(s):
                rms[t, c] = (s ** 2).mean()
    rms = rms + 1e-9
    k = np.ones(3) / 3
    base = np.apply_along_axis(lambda v: np.convolve(v, k, mode="same"), 0, rms)
    spike = np.log(rms / (base + 1e-9)).mean(1)
    return spike.reshape(-1, 1).astype(np.float32)


def mlp_cv(X, y, folds, nC, epochs=120, hidden=256, seed=1000):
    accs = []
    for f, (tr, te) in enumerate(folds):
        torch.manual_seed(seed)
        mu, sd = X[tr].mean(0), X[tr].std(0) + 1e-6
        A = torch.tensor((X[tr] - mu) / sd, dtype=torch.float32)
        B = torch.tensor((X[te] - mu) / sd, dtype=torch.float32)
        yt = torch.tensor(y[tr])
        m = nn.Sequential(nn.Linear(A.shape[1], hidden), nn.ReLU(), nn.Dropout(0.3),
                          nn.Linear(hidden, nC))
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
        with torch.no_grad():
            pr = m(B).argmax(1).numpy()
        accs.append(float(np.mean(pr == y[te])))
    return float(np.mean(accs)), float(np.std(accs))


def main() -> None:
    classes, y, fold_of = load_esc()
    folds = official_folds(fold_of)
    nC = len(classes)
    out = {}

    # ---------- A 单源 ----------
    PF = np.load(ROOT / "runs" / "feat_perframe.npy")
    ENV = np.load(ROOT / "runs" / "feat_frame_env12.npy")
    from exp_verify_second_half import build_features
    Xs = build_features(PF, ENV, 0, 40)

    import csv
    rows = list(csv.DictReader(open(ESC / "meta" / "esc50.csv", encoding="utf-8")))
    by = defaultdict(list)
    for r in rows:
        by[r["category"]].append(ESC / "audio" / r["filename"])
    paths = [p for c in classes for p in by[c]]
    W = [load_wav_sr(p, SR) for p in paths]
    TS = np.array([type_stats(w) for w in W], dtype=np.float32)

    a0, s0 = mlp_cv(Xs, y, folds, nC)
    a1, s1 = mlp_cv(np.hstack([Xs, TS]), y, folds, nC)
    print(f"[单源] 基線 378 维        {a0:.3f} ± {s0:.3f}")
    print(f"[单源] +6 类型统计量      {a1:.3f} ± {s1:.3f}   （{a1-a0:+.3f}）")
    out["single"] = {"base": round(a0, 4), "plus_type": round(a1, 4), "delta": round(a1 - a0, 4)}

    # ---------- B 混合 ----------
    Ec_a = np.load(ROOT / "runs" / "feat_energy8.npy")
    Ec_r = np.load(ROOT / "runs" / "power_mix.npz")["Ec"]
    am = np.load(ROOT / "runs" / "amp_mix_tri.npz")
    pm = np.load(ROOT / "runs" / "power_mix.npz")
    fm = np.load(ROOT / "runs" / "feat_mix_nch8.npz")
    tri, tei = fm["tri"], fm["tei"]
    Yte = [set([y[i], y[j]]) for i, j in tei]

    cache = ROOT / "runs" / "spike_ch.npz"
    if cache.exists():
        d = np.load(cache)
        Sp_c, Sp_tr, Sp_te = d["c"], d["tr"], d["te"]
    else:
        t0 = time.time()
        Sp_c = np.array([frame_spikiness(w) for w in W], dtype=np.float32)
        Sp_tr = np.array([frame_spikiness(_mix(W[i], W[j])) for i, j in tri], dtype=np.float32)
        Sp_te = np.array([frame_spikiness(_mix(W[i], W[j])) for i, j in tei], dtype=np.float32)
        np.savez_compressed(cache, c=Sp_c, tr=Sp_tr, te=Sp_te)
        print(f"逐帧突发性通道计算完成 ({time.time()-t0:.0f}s)")

    from exp_mixture_hybrid import metrics
    for use_spike in (False, True):
        P = []
        for f, (tr, te) in enumerate(folds):
            use_tr = np.where(fold_of[tri[:, 0]] == f + 1)[0]
            use_te = np.where(fold_of[tei[:, 0]] == f + 1)[0]
            Ya = np.vstack([Ec_a[tr], am["Etr"][use_tr]])
            Yr = np.vstack([Ec_r[tr], pm["Etr"][use_tr]])
            Yt = np.vstack([np.eye(nC, dtype=np.float32)[y[tr]],
                            np.clip(np.eye(nC, dtype=np.float32)[[y[tri[k, 0]] for k in use_tr]]
                                    + np.eye(nC, dtype=np.float32)[[y[tri[k, 1]] for k in use_tr]], 0, 1)])
            chans = [Ya, Yr] + ([Sp_tr[use_tr]] if use_spike else [])
            E = np.concatenate(chans, 1)                   # clean 部分：若无 spike 通道则补齐 0
            if use_spike and E.shape[0] != len(Yt):
                E = np.vstack([np.concatenate([Ec_a[tr], Ec_r[tr], Sp_c[tr]], 1),
                               np.concatenate([am["Etr"][use_tr], pm["Etr"][use_tr], Sp_tr[use_tr]], 1)])
            elif not use_spike:
                E = np.vstack([np.concatenate([Ec_a[tr], Ec_r[tr]], 1),
                               np.concatenate([am["Etr"][use_tr], pm["Etr"][use_tr]], 1)])
            X = torch.tensor(E, dtype=torch.float32)
            mu, sd = X.mean((0, 1), keepdim=True), X.std((0, 1), keepdim=True) + 1e-6
            A_ = ((X - mu) / sd).permute(0, 2, 1).unsqueeze(1).squeeze(1)
            A_ = A_.permute(0, 2, 1).unsqueeze(2) if False else A_
            # 变成 (S, C, frames, 8)
            A_ = ((X - mu) / sd).reshape(len(X), 40, -1).permute(0, 2, 1)
            Ytt = torch.tensor(Yt)
            torch.manual_seed(1000 + f)
            m = CNN2(nC, A_.shape[1])
            opt = torch.optim.Adam(m.parameters(), lr=1e-3, weight_decay=1e-4)
            sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=30)
            pw = torch.tensor([20.0] * nC)
            for ep in range(30):
                perm = torch.randperm(len(A_))
                for i in range(0, len(perm), 64):
                    ii = perm[i:i + 64]
                    loss = nn.functional.binary_cross_entropy_with_logits(m(A_[ii]), Ytt[ii], pos_weight=pw)
                    opt.zero_grad(set_to_none=True)
                    loss.backward()
                    opt.step()
                sch.step()
            m.eval()
            if use_spike:
                Ete = np.concatenate([am["Ete"][use_te], pm["Ete"][use_te], Sp_te[use_te]], 1)
            else:
                Ete = np.concatenate([am["Ete"][use_te], pm["Ete"][use_te]], 1)
            Xt = torch.tensor(Ete, dtype=torch.float32)
            Xt = ((Xt - mu.reshape(1, 40, -1)) / sd.reshape(1, 40, -1)) if False else Xt
            Xt = (Xt.reshape(len(Xt), 40, -1) - mu.reshape(1, 40, -1)) / (sd.reshape(1, 40, -1) + 1e-6)
            Xt = Xt.permute(0, 2, 1)
            with torch.no_grad():
                P.append(torch.sigmoid(m(Xt)).numpy())
        preds = np.vstack(P)
        mx = preds.max(1, keepdims=True)
        ps = [set(np.where(preds[i] >= 0.8 * mx[i, 0])[0].tolist()) for i in range(len(preds))]
        b, a, f1, sz = metrics(Yte, ps)
        tag = "加逐帧突发性通道" if use_spike else "基线 2 通道"
        print(f"[混合] {tag:16s} 全对 {b:.3f} 至少一个 {a:.3f} F1 {f1:.3f} 报 {sz:.2f}")
        out["mixture_" + ("spike" if use_spike else "base")] = {
            "both": round(b, 3), "any": round(a, 3), "f1": round(f1, 3), "set": round(sz, 2)}

    (ROOT / "runs" / "sound_type_features.json").write_text(
        json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print("\n→ runs/sound_type_features.json")


def _mix(a, b):
    n = min(len(a), len(b))
    return a[:n] / (np.sqrt((a[:n] ** 2).mean()) + 1e-9) + \
        b[:n] / (np.sqrt((b[:n] ** 2).mean()) + 1e-9)


if __name__ == "__main__":
    main()
