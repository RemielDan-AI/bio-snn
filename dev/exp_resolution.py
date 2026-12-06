"""分辨率扫描：频带数 n_ch × 帧数 n_frames（tau_m 保持 20 或按比例）。

上一轮发现：帧数 20→40（tau 不变）ESC 0.855→0.878，但 FSD 不动（0.46）。
这轮把**频带数**也打开：Net(n_ch=...) 里 ch_freq=geomspace(100,3500,n_ch)，是现成参数。

配置：
  (12, 20)  原设定
  (12, 40)
  (24, 40)
  (32, 40)
  (24, 20)

用法：python dev/exp_resolution.py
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
from run_eval import load_snn, load_temporal, mlp_ml_eval  # noqa: E402

from scipy.io import wavfile                             # noqa: E402
from scipy.signal import resample_poly                   # noqa: E402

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


def full_train_predict(F_esc, Y, F_test):
    torch.manual_seed(1000)
    mu, sd = F_esc.mean(0), F_esc.std(0) + 1e-6
    A = torch.tensor((F_esc - mu) / sd, dtype=torch.float32)
    yt = torch.tensor(Y, dtype=torch.float32)
    model = nn.Sequential(nn.Linear(A.shape[1], 128), nn.ReLU(), nn.Dropout(0.2),
                          nn.Linear(128, Y.shape[1]))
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
        return torch.sigmoid(model(torch.tensor((F_test - mu) / sd,
                                                dtype=torch.float32))).argmax(1).numpy()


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
    fsd_keys = [k for k in cand[-200:] if k in rel]
    W_fsd = [load_wav(POOL / rel[k]) for k in fsd_keys]
    labs_fsd = [by_file[k] for k in fsd_keys]

    ns = load_snn(ESC)
    Net = ns["Net"]
    temporal = load_temporal(ESC)["temporal_feats"]

    idx = np.random.default_rng(42).permutation(len(W_esc))
    parts = np.array_split(idx, 5)
    Y_esc = np.eye(len(CLASSES), dtype=np.float32)[y_esc]

    configs = [(12, 20), (12, 40), (24, 40), (32, 40), (24, 20)]
    out = {}
    for n_ch, nf in configs:
        t0 = time.time()
        net = Net(n_ch=n_ch, n_frames=nf, tau_m=20.0, seed=args.seed)
        nf_t = min(nf, 40)
        F_esc = np.array([np.concatenate([net.run(w), temporal(w, n_frames=nf_t)]) for w in W_esc])
        F_fsd = np.array([np.concatenate([net.run(w), temporal(w, n_frames=nf_t)]) for w in W_fsd])
        accs = []
        for f in range(5):
            tr = np.concatenate([parts[j] for j in range(5) if j != f])
            a, _ = mlp_ml_eval(F_esc, Y_esc, [(tr, parts[f])], len(CLASSES), epochs=200)
            accs.append(a[0])
        pred = full_train_predict(F_esc, Y_esc, F_fsd)
        fsd_hit = float(np.mean([CLASSES[p] in l for p, l in zip(pred, labs_fsd)]))
        print(f"n_ch={n_ch:3d} n_frames={nf:3d}  ESC {np.mean(accs):.3f}  FSD {fsd_hit:.3f}  "
              f"特征维度 {F_esc.shape[1]}  ({time.time()-t0:.0f}s)")
        out[f"ch{n_ch}_nf{nf}"] = {"esc": round(float(np.mean(accs)), 4),
                                   "fsd": round(fsd_hit, 4), "dim": int(F_esc.shape[1])}

    (ROOT / "runs" / "resolution.json").write_text(
        json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print("\n→ runs/resolution.json")


if __name__ == "__main__":
    main()
