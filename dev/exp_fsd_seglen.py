"""FSD 命不中的主因是段长吗？把 FSD 片段统一裁/补到 5 秒再测。

FSD 片段时长 1~30 秒，ESC 固定 5 秒。SNN 的 band_energy 按「等分帧」取每帧能量，
段长不同 → 每帧覆盖的时间也不同，特征分布会偏。

配置：用 ESC 400 条训练（BCE），同一批 FSD 200 条分别按
  as-is      原样
  crop5s     居中裁/补到 5 秒
  crop10s    居中裁/补到 10 秒
评估命中率（预测命中该片段任一标签）。

用法：python dev/exp_fsd_seglen.py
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


def fit_seconds(w: np.ndarray, sec: float) -> np.ndarray:
    n = int(sec * SR)
    if len(w) >= n:
        start = (len(w) - n) // 2
        return w[start:start + n]
    return np.pad(w, (0, n - len(w)))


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
    by_file, rel = defaultdict(set), {}
    for r in man:
        if r["source"] != "fsd50k":
            continue
        key = Path(r["path"]).name
        rel.setdefault(key, r["path"])
        by_file[key] |= {FSD2ESC[l] for l in r["orig_labels"] if l in FSD2ESC}
    cand = [k for k, v in by_file.items() if v]
    rng = np.random.default_rng(0)
    rng.shuffle(cand)
    keys = [k for k in cand[-200:] if k in rel]
    W_fsd = [load_wav(POOL / rel[k]) for k in keys]
    labs = [by_file[k] for k in keys]
    durs = np.array([len(w) / SR for w in W_fsd])
    print(f"FSD 片段 {len(W_fsd)} 条，时长 中位 {np.median(durs):.1f}s  "
          f"P10 {np.percentile(durs,10):.1f}s  P90 {np.percentile(durs,90):.1f}s")

    ns = load_snn(ESC)
    Net, temporal = ns["Net"], load_temporal(ESC)["temporal_feats"]

    def feats(w: np.ndarray) -> np.ndarray:
        return np.concatenate([net.run(w), temporal(w, n_frames=40)])

    t0 = time.time()
    net = Net(n_frames=40, tau_m=20.0, seed=args.seed)
    F_esc = np.array([feats(w) for w in W_esc])
    Y = np.eye(len(CLASSES), dtype=np.float32)[y_esc]
    variants = {"as-is": W_fsd,
                "crop5s": [fit_seconds(w, 5.0) for w in W_fsd],
                "crop10s": [fit_seconds(w, 10.0) for w in W_fsd]}
    F_var = {k: np.array([feats(w) for w in v]) for k, v in variants.items()}
    print(f"特征就绪 {time.time()-t0:.0f}s")

    torch.manual_seed(1000)
    mu, sd = F_esc.mean(0), F_esc.std(0) + 1e-6
    A = torch.tensor((F_esc - mu) / sd, dtype=torch.float32)
    yt = torch.tensor(Y, dtype=torch.float32)
    model = nn.Sequential(nn.Linear(A.shape[1], 128), nn.ReLU(), nn.Dropout(0.2),
                          nn.Linear(128, len(CLASSES)))
    opt = torch.optim.Adam(model.parameters(), lr=1e-3, weight_decay=1e-4)
    lossf = nn.BCEWithLogitsLoss()
    for _ in range(200):
        perm = torch.randperm(len(A))
        for i in range(0, len(perm), 64):
            ii = perm[i:i + 64]
            loss = lossf(model(A[ii]), yt[ii])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
    model.eval()

    out = {"duration": {"median": float(np.median(durs)), "p10": float(np.percentile(durs, 10)),
                        "p90": float(np.percentile(durs, 90))}}
    for name, F in F_var.items():
        with torch.no_grad():
            pred = torch.sigmoid(model(torch.tensor((F - mu) / sd,
                                                    dtype=torch.float32))).argmax(1).numpy()
        hit = float(np.mean([CLASSES[p] in l for p, l in zip(pred, labs)]))
        out[name] = round(hit, 4)
        print(f"{name:8s} 命中率 {hit:.3f}")

    (ROOT / "runs" / "fsd_seglen.json").write_text(
        json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print("\n→ runs/fsd_seglen.json")


if __name__ == "__main__":
    main()
