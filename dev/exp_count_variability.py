"""验证：「统计整段发放计数」会不会把上游的差异抹平？

假设（作者的）：读出层用的是「同一段时间内每个神经元的激活次数」，
如果这个计数在不同类之间变动很小，那么上游状态再可分，读出时也几乎不可分。

做法（ESC 50 类，每类 10 条 = 500 条；N=1200）：
  1. 统计每个神经元「整段计数」的变异系数 CV 与类别判别力 η²（组间/总方差）
  2. 用同一批脉冲，比较三种读出特征：
     totals    整段计数（现状）
     temporal  每神经元的时间维度统计：均值 + 时间 CV（std/mean）
     perframe  逐帧计数展开
  3. 对 L=1.0 与 L=1.4 各做一遍，看「上游更可分」在读出层是否兑现

用法：python dev/exp_count_variability.py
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
from run_eval import load_snn, load_temporal  # noqa: E402
from exp_space_size import load_wav, NetSpace, NF  # noqa: E402

ESC = ROOT.parent / "audio-cnn" / "data" / "ESC-50-master"
PER_CLASS = 10
LS = (1.0, 1.4)


def run_frames(net, wav):
    """返回 (n_frames, n_neurons) 的逐帧脉冲计数。"""
    env = net.band_energy(wav)
    V = np.zeros(net.n)
    pd = np.zeros(net.n)
    out = np.zeros((net.nf, net.n), dtype=np.float32)
    for t in range(net.nf):
        drive = env[t][net.ch]
        cnt = np.zeros(net.n)
        for _ in range(30):
            V0 = V.copy()
            act = (V[net.pre] > 2.0).astype(float)
            sg = np.where(net.is_e[net.pre], 1.0, -1.0)
            syn = np.bincount(net.post, weights=net.w * act * sg, minlength=net.n)
            if len(net.f_to):
                fld = 0.5 * np.bincount(net.f_to, weights=pd[net.f_from] * net.f_decay,
                                        minlength=net.n)
            else:
                fld = np.zeros(net.n)
            V += (1.0 / net.tau_m) * (drive * 5.0 + syn * 0.05 + fld - V) - 0.01
            spk = V > 2.0
            V[spk] = 0.0
            pd[:] = np.abs(V - V0)
            cnt += spk
        out[t] = cnt
    return out


def cv_acc(F, Y1, folds, classes_n, epochs=60):
    accs = []
    for f, (tr, te) in enumerate(folds):
        np.random.seed(1000 + f)
        torch.manual_seed(1000 + f)
        mu, sd = F[tr].mean(0), F[tr].std(0) + 1e-6
        A = torch.tensor((F[tr] - mu) / sd, dtype=torch.float32)
        yt = torch.tensor(Y1[tr])
        lab = Y1[tr].argmax(1)
        cnt = np.bincount(lab, minlength=classes_n).astype(np.float64)
        w = 1.0 / np.maximum(cnt[lab], 1)
        w = w / w.sum()
        m = nn.Linear(F.shape[1], classes_n)
        opt = torch.optim.Adam(m.parameters(), lr=5e-4, weight_decay=1e-3)
        lossf = nn.BCEWithLogitsLoss()
        for ep in range(epochs):
            perm = torch.from_numpy(np.random.choice(len(A), size=len(A), replace=True, p=w))
            for i in range(0, len(perm), 256):
                ii = perm[i:i + 256]
                loss = lossf(m(A[ii]), yt[ii])
                opt.zero_grad(set_to_none=True)
                loss.backward()
                opt.step()
        m.eval()
        with torch.no_grad():
            pr = m(torch.tensor((F[te] - mu) / sd, dtype=torch.float32)).argmax(1).numpy()
        accs.append(float(np.mean(pr == Y1[te].argmax(1))))
    return float(np.mean(accs))


def main() -> None:
    import csv
    rows = list(csv.DictReader(open(ESC / "meta" / "esc50.csv", encoding="utf-8")))
    classes = sorted({r["category"] for r in rows})
    ci = {c: i for i, c in enumerate(classes)}
    by = {}
    for r in rows:
        by.setdefault(r["category"], []).append(ESC / "audio" / r["filename"])
    W, y = [], []
    for c in classes:
        for p in by[c][:PER_CLASS]:
            W.append(load_wav(p))
            y.append(ci[c])
    y = np.array(y)
    nC = len(classes)
    Y1 = np.eye(nC, dtype=np.float32)[y]
    idx = np.random.default_rng(42).permutation(len(y))
    parts = np.array_split(idx, 5)
    folds = [(np.concatenate([parts[j] for j in range(5) if j != f]), parts[f]) for f in range(5)]

    temporal = load_temporal(ESC)["temporal_feats"]
    out = {}
    for L in LS:
        t0 = time.time()
        net = NetSpace(1200, 12, L=L, seed=1)
        P = np.array([run_frames(net, w) for w in W], dtype=np.float32)   # (S, T, N)
        print(f"L={L}: 逐帧脉冲 {P.shape} ({time.time()-t0:.0f}s)")

        totals = P.sum(1)                       # (S, N)
        # 每神经元的时间统计
        mean_t = P.mean(1)
        cv_t = P.std(1) / (mean_t + 1e-6)
        # 每个神经元整段计数的 CV / η²
        cv = totals.std(0) / (totals.mean(0) + 1e-9)
        grand = totals.mean(0)
        ss_tot = ((totals - grand) ** 2).sum(0) + 1e-9
        ss_between = np.zeros(totals.shape[1])
        for c in range(nC):
            m = totals[y == c].mean(0)
            ss_between += (m - grand) ** 2 * (y == c).sum()
        eta2 = ss_between / ss_tot

        F_tot = np.concatenate([totals, np.array([temporal(w, n_frames=NF) for w in W])], 1)
        F_tmp = np.concatenate([np.hstack([mean_t, cv_t]),
                                np.array([temporal(w, n_frames=NF) for w in W])], 1)
        F_pf = np.concatenate([P.reshape(len(P), -1),
                               np.array([temporal(w, n_frames=NF) for w in W])], 1)

        a_tot = cv_acc(F_tot, Y1, folds, nC)
        a_tmp = cv_acc(F_tmp, Y1, folds, nC)
        a_pf = cv_acc(F_pf, Y1, folds, nC)
        out[L] = {"cv_neuron_median": round(float(np.median(cv)), 3),
                  "frac_cv_lt_0.1": round(float((cv < 0.1).mean()), 3),
                  "eta2_median": round(float(np.median(eta2)), 4),
                  "frac_eta2_lt_0.05": round(float((eta2 < 0.05).mean()), 3),
                  "eta2_sum": round(float(eta2.sum()), 1),
                  "acc_totals": round(a_tot, 4), "acc_temporal": round(a_tmp, 4),
                  "acc_perframe": round(a_pf, 4),
                  "secs": round(time.time() - t0, 0)}
        o = out[L]
        print(f"  计数 CV 中位 {o['cv_neuron_median']:.3f}（{o['frac_cv_lt_0.1']*100:.0f}% 神经元 CV<0.1）")
        print(f"  单神经元 η² 中位 {o['eta2_median']:.4f}（{o['frac_eta2_lt_0.05']*100:.0f}% 神经元 η²<0.05），"
              f"Ση²={o['eta2_sum']:.0f}")
        print(f"  读出：totals {o['acc_totals']:.3f} | temporal(均值+时间CV) {o['acc_temporal']:.3f} | "
              f"perframe {o['acc_perframe']:.3f}")

    (ROOT / "runs" / "count_variability.json").write_text(
        json.dumps({str(k): v for k, v in out.items()}, ensure_ascii=False, indent=2),
        encoding="utf-8")
    print("\n→ runs/count_variability.json")


if __name__ == "__main__":
    main()
