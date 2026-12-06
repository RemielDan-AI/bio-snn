"""FSD 命中率低，是标签映射太松吗？按映射的紧/松分组看。

「紧」映射（几乎同名）：Dog→dog, Thunder/Thunderstorm→thunderstorm, Sneeze→sneezing,
                    Clock/Tick→clock_tick, Rain→rain
「松」映射（语义近似）：Fire→crackling_fire, Waves_and_surf/Ocean→sea_waves,
                    Crying_and_sobbing→crying_baby, Bird_vocalization→chirping_birds,
                    Chicken_and_rooster/Crow→rooster

用法：python dev/exp_fsd_mapping.py
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from collections import Counter, defaultdict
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
TIGHT = {"Dog", "Thunder", "Thunderstorm", "Sneeze", "Clock", "Tick", "Tick-tock", "Rain"}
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
        key = Path(r["path"]).name
        rel.setdefault(key, r["path"])
        d = info.setdefault(key, {"labels": set(), "src_labels": []})
        d["src_labels"] = r["orig_labels"]
        d["labels"] |= {FSD2ESC[l] for l in r["orig_labels"] if l in FSD2ESC}
    cand = [k for k, v in info.items() if v["labels"]]
    rng = np.random.default_rng(0)
    rng.shuffle(cand)
    keys = [k for k in cand[-200:] if k in rel]
    W = [load_wav(POOL / rel[k]) for k in keys]
    labs = [info[k]["labels"] for k in keys]
    # 每个片段按「第一个命中我们类别的源标签」判定紧/松
    kind = []
    for k in keys:
        src = [l for l in info[k]["src_labels"] if l in FSD2ESC]
        kind.append("tight" if src and src[0] in TIGHT else "loose")
    print(f"FSD 200 条：紧 {kind.count('tight')} / 松 {kind.count('loose')}")

    ns = load_snn(ESC)
    Net, temporal = ns["Net"], load_temporal(ESC)["temporal_feats"]

    t0 = time.time()
    net = Net(n_frames=40, tau_m=20.0, seed=args.seed)

    def feats(w):
        return np.concatenate([net.run(w), temporal(w, n_frames=40)])

    F_esc = np.array([feats(w) for w in W_esc])
    F_fsd = np.array([feats(w) for w in W])
    Y = np.eye(len(CLASSES), dtype=np.float32)[y_esc]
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
    with torch.no_grad():
        pred = torch.sigmoid(model(torch.tensor((F_fsd - mu) / sd,
                                                dtype=torch.float32))).argmax(1).numpy()
    hits = [CLASSES[p] in l for p, l in zip(pred, labs)]
    print(f"总命中 {np.mean(hits):.3f}")
    for g in ("tight", "loose"):
        m = [i for i, k in enumerate(kind) if k == g]
        if m:
            print(f"  {g:6s} n={len(m):3d} 命中 {np.mean([hits[i] for i in m]):.3f}")
    per = defaultdict(lambda: [0, 0])
    for p, l, k in zip(pred, labs, kind):
        tgt = sorted(l)[0]
        per[tgt][0] += int(CLASSES[p] in l)
        per[tgt][1] += 1
    print("逐类：", {c: f"{h}/{n}" for c, (h, n) in sorted(per.items())})

    (ROOT / "runs" / "fsd_mapping.json").write_text(json.dumps(
        {"overall": round(float(np.mean(hits)), 4),
         "tight": round(float(np.mean([hits[i] for i, k in enumerate(kind) if k == "tight"])), 4),
         "loose": round(float(np.mean([hits[i] for i, k in enumerate(kind) if k == "loose"])), 4),
         "per_class": {c: h / n for c, (h, n) in per.items()}}, ensure_ascii=False, indent=2),
        encoding="utf-8")
    print(f"用时 {time.time()-t0:.0f}s → runs/fsd_mapping.json")


if __name__ == "__main__":
    main()
