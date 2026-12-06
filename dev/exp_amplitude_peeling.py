"""按振幅分层「剥洋葱」：把混合音频按振幅区间切成几份，分别送进网络，再合并结果。

动机（你的想法）：系统现在基本输出「最响的那个」；
如果把音频按振幅分成几层、每次只保留一层（等于把主导源与其外的部分分开），
多次输入后把结果合起来，也许能同时得到两个源。

做法（先在测试集上验证「分层是否真的改变了预测」）：
  对每个双源混合片段，按 |x| 的四分位生成 4 个版本：
    L1 只留最响的 25%（≥ q75）
    L2 q50–q75
    L3 q25–q50
    L4 只留最轻的 25%（< q25）
  用单源混合模型（models/hybrid-v12.pt）分别预测这四个版本 + 完整片段，
  然后看：不同层给出的类是否不同？合并后能否覆盖两个源？

用法：python dev/exp_amplitude_peeling.py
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
N_TEST = 400


def mix_two(a, b):
    n = min(len(a), len(b))
    return a[:n] / (np.sqrt((a[:n] ** 2).mean()) + 1e-9) + \
        b[:n] / (np.sqrt((b[:n] ** 2).mean()) + 1e-9)


def gates(x):
    a = np.abs(x)
    q = np.quantile(a, [0.25, 0.5, 0.75])
    out = {}
    out["L1_top25"] = np.where(a >= q[2], x, 0.0)
    out["L2_50_75"] = np.where((a >= q[1]) & (a < q[2]), x, 0.0)
    out["L3_25_50"] = np.where((a >= q[0]) & (a < q[1]), x, 0.0)
    out["L4_bot25"] = np.where(a < q[0], x, 0.0)
    return out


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


class SingleHybrid(nn.Module):
    def __init__(self, n_snn=378, n_cls=50):
        super().__init__()
        self.cnn = nn.Sequential(
            nn.Conv2d(1, 32, 3, padding=1), nn.BatchNorm2d(32), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(32, 64, 3, padding=1), nn.BatchNorm2d(64), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(64, 128, 3, padding=1), nn.BatchNorm2d(128), nn.ReLU(),
            nn.AdaptiveAvgPool2d(1), nn.Flatten())
        self.mlp = nn.Sequential(nn.Linear(n_snn, 256), nn.ReLU(), nn.Dropout(0.0))
        self.head = nn.Sequential(nn.Linear(128 + 256, 256), nn.ReLU(), nn.Dropout(0.0),
                                  nn.Linear(256, n_cls))

    def forward(self, e, x):
        return self.head(torch.cat([self.cnn(e), self.mlp(x)], 1))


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

    ckpt = torch.load(ROOT / "models" / "hybrid-v12.pt", map_location="cpu", weights_only=False)
    model = SingleHybrid(n_snn=378, n_cls=len(ckpt["classes"]))
    model.load_state_dict(ckpt["state_dict"])
    model.eval()
    e_mu, e_sd = ckpt["e_mu"], ckpt["e_sd"]
    s_mu = np.array(ckpt["s_mu"], dtype=np.float32)
    s_sd = np.array(ckpt["s_sd"], dtype=np.float32)

    net_in = NetBand(n=N, n_ch=NCH, L=L, seed=1, sr=SR, fmin=100, fmax=3500)
    net = FastSTDPNet(n=N, n_ch=NCH, L=L, seed=1, a_plus=AP)

    def predict(x):
        E = net_in.band_energy(x)[None, :, :]                 # (1,40,8)
        counts = snn_counts(net_in, net, x)
        T = temporal(x, n_frames=NF)
        X = np.concatenate([counts, T])[None, :]
        em = torch.tensor((E - e_mu) / (e_sd + 1e-6), dtype=torch.float32).permute(0, 2, 1).unsqueeze(1)
        xm = torch.tensor((X - s_mu) / s_sd, dtype=torch.float32)
        with torch.no_grad():
            p = torch.softmax(model(em, xm), 1).numpy()[0]
        return int(p.argmax()), float(p.max())

    rng = np.random.default_rng(11)
    # 只测官方折的测试折配对
    _, te = folds[0]
    pairs = []
    perm = rng.permutation(len(te))
    for a in range(0, len(perm) - 1, 2):
        i, j = te[perm[a]], te[perm[a + 1]]
        if y[i] != y[j]:
            pairs.append((i, j))
        if len(pairs) >= N_TEST:
            break
    print(f"测试 {len(pairs)} 个双源片段")

    t0 = time.time()
    res = {"full": [], "L1": [], "L2": [], "L3": [], "L4": []}
    for n, (i, j) in enumerate(pairs):
        x = mix_two(W[i], W[j])
        k_full, _ = predict(x)
        res["full"].append(k_full)
        for tag, xg in gates(x).items():
            k, _ = predict(xg)
            res[tag[:2]].append(k)
        if (n + 1) % 100 == 0:
            print(f"  {n+1}/{len(pairs)} ({time.time()-t0:.0f}s)")

    srcs = [(y[i], y[j]) for i, j in pairs]

    def stats(keys):
        anyr = both = 0
        for s, idx in zip(srcs, range(len(srcs))):
            pred = set(res[k][idx] for k in keys)
            anyr += int(any(p in s for p in pred))
            both += int(all(p in s for p in pred))
        return anyr / len(srcs), both / len(srcs)

    out = {}
    for name, keys in (("仅完整片段", ["full"]), ("仅最响层 L1", ["L1"]),
                       ("L1+L4", ["L1", "L4"]), ("全部四层", ["L1", "L2", "L3", "L4"]),
                       ("完整+四层", ["full", "L1", "L2", "L3", "L4"])):
        a, b = stats(keys)
        out[name] = {"any": round(a, 3), "both": round(b, 3)}
        print(f"{name:12s} 至少一个 {a:.3f}  两个都覆盖 {b:.3f}")

    # 不同层给出的预测是否不同
    diff = float(np.mean([len(set(res[k][i] for k in ("L1", "L2", "L3", "L4"))) for i in range(len(srcs))]))
    out["mean_distinct_preds_across_4_layers"] = round(diff, 2)
    print(f"四个振幅层给出的不同预测数（平均）：{diff:.2f}")

    (ROOT / "runs" / "amplitude_peeling.json").write_text(
        json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print("\n→ runs/amplitude_peeling.json")


if __name__ == "__main__":
    main()
