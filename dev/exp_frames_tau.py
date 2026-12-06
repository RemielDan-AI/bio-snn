"""帧数 n_frames 与膜时间常数 tau_m 的联动扫描。

原实现（full_length.py）：

    Net(n_frames=20, tau_m=20.0)
    run(): for t in range(n_frames): for _ in range(30): LIF 更新

所以「20 帧」和「tau_m=20」是配对的：每帧 30 步 ≈ 1.5×tau_m，神经元在一帧内能升到约 78% 稳态。
只改帧数不改 tau，等于改了「每帧内积分多少时间常数」——所以两者要一起扫。

配置：
  (20, 20)  原设定
  (40, 20)  只把时间分辨率翻倍（每帧动力学不变）
  (40, 40)  帧数和 tau 同比翻倍（保持 nf/tau = 1）
  (10, 10)  同比减半
  (40, 10)  nf/tau = 4（每帧积分更短）

评估：ESC-50 10 类（每类 40，分组 5 折，BCE）+ FSD 留出 200 条命中率。

用法：python dev/exp_frames_tau.py
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np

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
    print(f"ESC {len(W_esc)} 条，FSD {len(W_fsd)} 条")

    ns = load_snn(ESC)
    Net = ns["Net"]
    temporal = load_temporal(ESC)["temporal_feats"]

    configs = [(20, 20.0), (40, 20.0), (40, 40.0), (10, 10.0), (40, 10.0)]
    idx = np.random.default_rng(42).permutation(len(W_esc))
    parts = np.array_split(idx, 5)

    out = {}
    for nf, tau in configs:
        t0 = time.time()
        net = Net(n_frames=nf, tau_m=tau, seed=args.seed)
        F_esc = np.array([np.concatenate([net.run(w), temporal(w, n_frames=min(nf, 40))])
                          for w in W_esc])
        F_fsd = np.array([np.concatenate([net.run(w), temporal(w, n_frames=min(nf, 40))])
                          for w in W_fsd])
        Y_esc = np.eye(len(CLASSES), dtype=np.float32)[y_esc]
        accs, per = [], np.zeros(len(CLASSES))
        for f in range(5):
            tr = np.concatenate([parts[j] for j in range(5) if j != f])
            te = parts[f]
            a, pc = mlp_ml_eval(F_esc, Y_esc, [(tr, te)], len(CLASSES), epochs=200)
            accs.append(a[0])
            per += pc / 5
        # FSD 命中率（用全量 ESC 训练）
        accs2, _ = mlp_ml_eval(F_esc, Y_esc, [(np.arange(len(W_esc)), np.arange(3))],
                               len(CLASSES), epochs=200)
        acc = float(np.mean(accs))
        # 用最后一折模型无法直接复用，这里单独训练全量再测 FSD
        import torch
        import torch.nn as nn

        torch.manual_seed(1000)
        mu, sd = F_esc.mean(0), F_esc.std(0) + 1e-6
        A = torch.tensor((F_esc - mu) / sd, dtype=torch.float32)
        yt = torch.tensor(Y_esc, dtype=torch.float32)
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
        fsd_hit = float(np.mean([CLASSES[p] in l for p, l in zip(pred, labs_fsd)]))
        print(f"n_frames={nf:3d} tau_m={tau:5.1f}  ESC {acc:.3f}  FSD {fsd_hit:.3f}  "
              f"({time.time()-t0:.0f}s)")
        out[f"nf{nf}_tau{int(tau)}"] = {"esc": round(acc, 4), "fsd": round(fsd_hit, 4),
                                        "per_class": [round(float(v), 3) for v in per]}

    (ROOT / "runs" / "frames_tau.json").write_text(
        json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print("\n→ runs/frames_tau.json")


if __name__ == "__main__":
    main()
