"""混合任务评估：一段音频里同时有 1/2/3/4 个事件，模型能不能都检出来。

构造：从 ESC 留出折里取 K 个**不同类**的片段，等能量相加（每段先归一化 RMS），
得到 K 事件的混合片段；K=1 就是单标签基线。

对比两个模型：
  A 只用 ESC 单标签训练（400 条，5 折）
  B ESC + 640 条 FSD 混合样本（多热标签）训练

指标：逐类 F1（多标签，阈值 0.5）、「全部命中」率、以及各类事件数下的总体 F1。

用法：python dev/exp_mixture_tasks.py
"""
from __future__ import annotations

import argparse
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
from run_eval import load_snn, load_temporal  # noqa: E402

from scipy.io import wavfile                   # noqa: E402
from scipy.signal import resample_poly         # noqa: E402

ESC = ROOT.parent / "audio-cnn" / "data" / "ESC-50-master"
POOL = ROOT / "data" / "pool"
SR = 8000
CLASSES = ["dog", "rain", "sea_waves", "crying_baby", "clock_tick",
           "sneezing", "rooster", "crackling_fire", "chirping_birds", "thunderstorm"]
FSD2ESC = {
    "Dog": "dog", "Rain": "rain", "Raindrop": "rain",
    "Waves_and_surf": "sea_waves", "Ocean": "sea_waves",
    "Crying_and_sobbing": "crying_baby",
    "Clock": "clock_tick", "Tick": "clock_tick", "Tick-tock": "clock_tick",
    "Sneeze": "sneezing", "Chicken_and_rooster": "rooster", "Crow": "rooster",
    "Crackle": "crackling_fire", "Fire": "crackling_fire",
    "Chirp_and_tweet": "chirping_birds",
    "Bird_vocalization_and_bird_call_and_bird_song": "chirping_birds",
    "Thunder": "thunderstorm", "Thunderstorm": "thunderstorm",
}


def load_wav(p: Path) -> np.ndarray:
    fs, x = wavfile.read(p)
    x = x.astype(np.float32)
    if x.ndim > 1:
        x = x.mean(1)
    if fs != SR:
        g = np.gcd(SR, fs)
        x = resample_poly(x, SR // g, fs // g)
    return x / (np.abs(x).max() + 1e-9)


def mix_k(wavs: list[np.ndarray]) -> np.ndarray:
    n = max(len(w) for w in wavs)
    out = np.zeros(n, dtype=np.float32)
    for w in wavs:
        w = w[:n]
        out[: len(w)] += w / (np.sqrt(np.mean(w ** 2)) + 1e-9)
    return out / (np.abs(out).max() + 1e-9)


def train(F, Y, epochs=200):
    torch.manual_seed(1000)
    mu, sd = F.mean(0), F.std(0) + 1e-6
    A = torch.tensor((F - mu) / sd, dtype=torch.float32)
    yt = torch.tensor(Y, dtype=torch.float32)
    model = nn.Sequential(nn.Linear(A.shape[1], 128), nn.ReLU(), nn.Dropout(0.2),
                          nn.Linear(128, Y.shape[1]))
    opt = torch.optim.Adam(model.parameters(), lr=1e-3, weight_decay=1e-4)
    lossf = nn.BCEWithLogitsLoss()
    for _ in range(epochs):
        perm = torch.randperm(len(A))
        for i in range(0, len(perm), 64):
            ii = perm[i:i + 64]
            loss = lossf(model(A[ii]), yt[ii])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
    model.eval()
    return model, mu, sd


def scores(model, mu, sd, F):
    with torch.no_grad():
        return torch.sigmoid(model(torch.tensor((F - mu) / sd,
                                                dtype=torch.float32))).numpy()


def f1_from(pred_bin, true_bin):
    tp = (pred_bin & true_bin).sum()
    fp = (pred_bin & ~true_bin).sum()
    fn = (~pred_bin & true_bin).sum()
    prec = tp / max(tp + fp, 1)
    rec = tp / max(tp + fn, 1)
    return 2 * prec * rec / max(prec + rec, 1e-9), prec, rec


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=1)
    args = ap.parse_args()

    import csv
    rows = list(csv.DictReader(open(ESC / "meta" / "esc50.csv", encoding="utf-8")))
    esc = {c: [ESC / "audio" / r["filename"] for r in rows if r["category"] == c]
           for c in CLASSES}
    W_esc = [load_wav(p) for c in CLASSES for p in esc[c]]
    y_esc = np.array([i for i, c in enumerate(CLASSES) for _ in esc[c]])

    man = [json.loads(l) for l in
           (POOL / "manifest.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    info, rel = {}, {}
    for r in man:
        if r["source"] != "fsd50k":
            continue
        k = Path(r["path"]).name
        rel.setdefault(k, r["path"])
        info.setdefault(k, set())
        info[k] |= {FSD2ESC[l] for l in r["orig_labels"] if l in FSD2ESC}
    seen, picks = set(), []
    for c in CLASSES:
        cc = sorted(k for k, v in info.items() if c in v and k not in seen)[:64]
        picks += cc
        seen |= set(cc)

    ns = load_snn(ESC)
    Net, temporal = ns["Net"], load_temporal(ESC)["temporal_feats"]
    t0 = time.time()
    net = Net(n_frames=40, tau_m=20.0, seed=args.seed)

    def feats(w):
        return np.concatenate([net.run(w), temporal(w, n_frames=40)])

    F_esc = np.array([feats(w) for w in W_esc])
    F_fsd = np.array([feats(load_wav(POOL / rel[k])) for k in picks])
    Y_fsd = np.zeros((len(picks), len(CLASSES)), dtype=np.float32)
    for i, k in enumerate(picks):
        for c in info[k]:
            Y_fsd[i, CLASSES.index(c)] = 1.0
    print(f"特征就绪 {time.time()-t0:.0f}s")

    rng = np.random.default_rng(0)
    idx = np.random.default_rng(42).permutation(len(W_esc))
    parts = np.array_split(idx, 5)

    out = {}
    for name, use_fsd in (("esc_only", False), ("esc_plus_fsd", True)):
        res = defaultdict(lambda: {"f1": [], "exact": [], "per_class": np.zeros(len(CLASSES)),
                                   "npc": np.zeros(len(CLASSES))})
        for f in range(5):
            tr = np.concatenate([parts[j] for j in range(5) if j != f])
            te = parts[f]
            F = F_esc[tr]
            Y = np.eye(len(CLASSES), dtype=np.float32)[y_esc[tr]]
            if use_fsd:
                F = np.vstack([F, F_fsd])
                Y = np.vstack([Y, Y_fsd])
            model, mu, sd = train(F, Y)

            # 用留出折构造 1/2/3/4 事件的混合
            pool_by_class = defaultdict(list)
            for i in te:
                pool_by_class[y_esc[i]].append(W_esc[i])
            for K in (1, 2, 3, 4):
                n_mix = 200 if K == 1 else (120 if K == 2 else (60 if K == 3 else 30))
                mixes, labels = [], []
                for _ in range(n_mix):
                    cs = rng.choice(len(CLASSES), K, replace=False)
                    wavs = [pool_by_class[c][rng.integers(len(pool_by_class[c]))] for c in cs]
                    mixes.append(mix_k(wavs))
                    lab = np.zeros(len(CLASSES), dtype=bool)
                    lab[cs] = True
                    labels.append(lab)
                Fmix = np.array([feats(w) for w in mixes])
                prob = scores(model, mu, sd, Fmix)
                pred = prob > 0.5
                true = np.array(labels)
                f1, prec, rec = f1_from(pred, true)
                exact = float(np.mean([np.array_equal(p, t) for p, t in zip(pred, true)]))
                res[K]["f1"].append(f1)
                res[K]["exact"].append(exact)
                for c in range(len(CLASSES)):
                    m = true[:, c]
                    if m.sum():
                        res[K]["per_class"][c] += (pred[m, c].mean()) / 5
                        res[K]["npc"][c] += m.sum() / 5
        for K in (1, 2, 3, 4):
            r = res[K]
            print(f"{name:14s} K={K}  F1 {np.mean(r['f1']):.3f}  全中率 {np.mean(r['exact']):.3f}")
            out[f"{name}_K{K}"] = {"f1": round(float(np.mean(r["f1"])), 4),
                                   "exact": round(float(np.mean(r["exact"])), 4),
                                   "per_class_recall": [round(float(v), 3) for v in r["per_class"]]}

    (ROOT / "runs" / "mixture_tasks.json").write_text(
        json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print("\n→ runs/mixture_tasks.json")


if __name__ == "__main__":
    main()
