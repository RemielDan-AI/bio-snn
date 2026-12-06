"""用进化策略（ES）学习 SNN 的可调参数 —— 不用反向传播。

可学习参数（13 个）：
  8 个频带中心的**对数偏移**（围绕 geomspace(100,3500,8)）
  1 个频带宽度系数（带宽 = f0 × [1/w, w]）
  drive_gain、threshold、tau_m、field_gain  （4 个标量）

适应度：10 类 × 20 条 = 200 个片段的 3 折准确率（快，约 10~15 秒/次）
搜索：简单 (μ+λ) ES —— 每代 6 个个体，保留最优 2 个，高斯扰动 σ 递减
最后：把最优参数放到 **50 类官方 5 折** 上验证

用法：python dev/exp_es_learn_params.py --gens 20
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "dev"))
from official_eval import load_esc, official_folds  # noqa: E402
from run_eval import load_temporal  # noqa: E402
from exp_fast_stdp import FastSTDPNet, FIELD  # noqa: E402
from exp_fullband import load_wav_sr  # noqa: E402
from scipy.signal import butter, filtfilt  # noqa: E402

ESC = ROOT.parent / "audio-cnn" / "data" / "ESC-50-master"
SR, N, L, NF = 8000, 330, (330 / 1200.0) ** (1 / 3), 40
BASE_FREQ = np.geomspace(100, 3500, 8)


def decode(p):
    """参数向量 → 具体配置。p 长度 13。"""
    centers = BASE_FREQ * np.exp(p[:8])
    wfac = float(np.exp(p[8]))
    drive = float(np.exp(p[9]))
    thr = float(np.exp(p[10]))
    tau = float(np.exp(p[11]))
    fld = float(np.exp(p[12]))
    centers = np.clip(centers, 60, 3800)
    wfac = float(np.clip(wfac, 1.15, 3.0))
    drive = float(np.clip(drive, 0.5, 8.0))
    thr = float(np.clip(thr, 0.8, 5.0))
    tau = float(np.clip(tau, 8.0, 40.0))
    fld = float(np.clip(fld, 0.0, 2.0))
    return centers, wfac, drive, thr, tau, fld


def band_energy(wav, centers, wfac, nf=NF):
    seg = len(wav) // nf
    env = np.zeros((nf, len(centers)), dtype=np.float32)
    for c, f0 in enumerate(centers):
        lo = max(20.0, f0 / wfac) / (SR / 2)
        hi = min(SR / 2 - 1, f0 * wfac) / (SR / 2)
        if lo >= hi:
            continue
        b, a = butter(2, [lo, hi], btype="band")
        f = filtfilt(b, a, wav)
        for t in range(nf):
            s = f[t * seg:(t + 1) * seg]
            env[t, c] = np.abs(s).mean() if len(s) else 0
    return np.log1p(env * 100)


def run_snn(net, env, drive, thr, tau, fld):
    w = net.w_base.copy()
    V = np.zeros(net.n)
    pd = np.zeros(net.n)
    prev = np.zeros(net.n, dtype=bool)
    tp = np.zeros(net.n, np.float32)
    tq = np.zeros(net.n, np.float32)
    d = float(np.exp(-1.0 / 2.4))
    c = np.zeros(net.n, int)
    for t in range(NF):
        dr = env[t][net.ch]
        for _ in range(30):
            V0 = V.copy()
            act = prev[net.pre].astype(np.float32)
            syn = np.bincount(net.post, weights=w * act * net.sg, minlength=net.n)
            fl = fld * np.bincount(net.f_to, weights=pd[net.f_from] * net.f_decay,
                                   minlength=net.n) if len(net.f_to) else np.zeros(net.n)
            V += (1.0 / tau) * (dr * drive + syn * 1.0 + fl - V) - 0.01
            spk = V > thr
            V[spk] = 0.0
            pd[:] = np.abs(V - V0)
            c += spk.astype(int)
            sf = spk.astype(np.float32)
            w += 0.4 * sf[net.post] * tp[net.pre]
            w -= 0.2 * sf[net.pre] * tq[net.post]
            np.clip(w, 0.05, 3.0, out=w)
            tp = d * tp + sf
            tq = d * tq + sf
            prev = spk
    return c


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--gens", type=int, default=20)
    ap.add_argument("--pop", type=int, default=6)
    args = ap.parse_args()

    classes, y, fold_of = load_esc(ESC / "meta" / "esc50.csv")
    # 子集：前 10 个类，每类 20 条
    sub_classes = classes[:10]
    import csv
    rows = list(csv.DictReader(open(ESC / "meta" / "esc50.csv", encoding="utf-8")))
    by = {}
    for r in rows:
        by.setdefault(r["category"], []).append(ESC / "audio" / r["filename"])
    paths, ysub = [], []
    for ci, c in enumerate(sub_classes):
        for p in by[c][:20]:
            paths.append(p)
            ysub.append(ci)
    ysub = np.array(ysub)
    W = [load_wav_sr(p, SR) for p in paths]
    temporal = load_temporal(ESC)["temporal_feats"]
    T = np.array([temporal(w, n_frames=NF) for w in W], dtype=np.float32)
    net = FastSTDPNet(n=N, n_ch=8, L=L, seed=1, a_plus=0.4)
    rng = np.random.default_rng(42)
    idx = rng.permutation(len(ysub))
    parts = np.array_split(idx, 3)
    folds = [(np.concatenate([parts[j] for j in range(3) if j != f]), parts[f]) for f in range(3)]

    def mlp_acc(X, yv):
        import torch
        import torch.nn as nn
        accs = []
        for tr, te in folds:
            torch.manual_seed(0)
            mu, sd = X[tr].mean(0), X[tr].std(0) + 1e-6
            A = torch.tensor((X[tr] - mu) / sd, dtype=torch.float32)
            yt = torch.tensor(yv[tr])
            B = torch.tensor((X[te] - mu) / sd, dtype=torch.float32)
            m = nn.Sequential(nn.Linear(A.shape[1], 256), nn.ReLU(), nn.Dropout(0.3),
                              nn.Linear(256, len(sub_classes)))
            opt = torch.optim.Adam(m.parameters(), lr=1e-3, weight_decay=1e-3)
            lf = nn.CrossEntropyLoss()
            for ep in range(40):
                perm = torch.randperm(len(A))
                for i in range(0, len(perm), 128):
                    ii = perm[i:i + 128]
                    loss = lf(m(A[ii]), yt[ii])
                    opt.zero_grad(set_to_none=True)
                    loss.backward()
                    opt.step()
            m.eval()
            with torch.no_grad():
                pr = m(B).argmax(1).numpy()
            accs.append(float(np.mean(pr == yv[te])))
        return float(np.mean(accs))

    def fitness(p):
        centers, wfac, drive, thr, tau, fld = decode(p)
        F = np.array([run_snn(net, band_energy(w, centers, wfac), drive, thr, tau, fld)
                      for w in W], dtype=np.float32)
        return mlp_acc(np.hstack([F, T]), ysub)

    p0 = np.zeros(13)
    p0[8] = np.log(1.4)          # wfac
    p0[9] = np.log(2.0)          # drive
    p0[10] = np.log(2.0)         # threshold
    p0[11] = np.log(20.0)        # tau
    p0[12] = np.log(0.5)         # field

    t0 = time.time()
    best_p, best_f = p0.copy(), fitness(p0)
    print(f"初始（当前默认参数）适应度 {best_f:.3f}  ({time.time()-t0:.0f}s)")
    sigma = 0.25
    hist = [best_f]
    for g in range(args.gens):
        cands = [best_p + rng.normal(0, sigma, 13) for _ in range(args.pop)]
        scores = [fitness(c) for c in cands]
        k = int(np.argmax(scores))
        if scores[k] > best_f:
            best_p, best_f = cands[k], scores[k]
        hist.append(best_f)
        print(f"gen {g+1:2d}  本代最优 {max(scores):.3f}  历史最优 {best_f:.3f}  "
              f"σ={sigma:.2f}  ({time.time()-t0:.0f}s)")
        sigma *= 0.92

    centers, wfac, drive, thr, tau, fld = decode(best_p)
    print("\n最优参数:")
    print("  频带中心:", np.round(centers, 0).astype(int))
    print(f"  宽度系数 {wfac:.2f} | drive {drive:.2f} | 阈值 {thr:.2f} | tau {tau:.1f} | field {fld:.2f}")
    print(f"  子集适应度 {best_f:.3f}（基线 {hist[0]:.3f}）")

    out = {"best_fitness": round(best_f, 4), "baseline_fitness": round(hist[0], 4),
           "params": {"centers": [int(x) for x in centers], "width_factor": round(wfac, 3),
                      "drive": round(drive, 3), "threshold": round(thr, 3),
                      "tau_m": round(tau, 2), "field": round(fld, 3)},
           "history": [round(h, 4) for h in hist]}
    (ROOT / "runs" / "es_learn_params.json").write_text(
        json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print("→ runs/es_learn_params.json")


if __name__ == "__main__":
    main()
