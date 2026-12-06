"""样本效率对照：同样条数下，ESC 单标签 vs FSD 混合样本谁更值钱。

ESC：每类取前 n 条做训练，剩下的 40-n 条做测试（不重叠）
FSD：每类取 n 条混合样本做训练，测试仍是 ESC 剩下的那部分（同分布对比）

n = 5 / 10 / 20 / 40。

用法：python dev/exp_sample_efficiency.py
"""
from __future__ import annotations

import argparse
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


def train_predict(F, Y, F_test, epochs=300):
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

    man = [json.loads(l) for l in
           (POOL / "manifest.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    info, rel = {}, {}
    for r in man:
        if r["source"] != "fsd50k":
            continue
        key = Path(r["path"]).name
        rel.setdefault(key, r["path"])
        info.setdefault(key, set())
        info[key] |= {FSD2ESC[l] for l in r["orig_labels"] if l in FSD2ESC}

    ns = load_snn(ESC)
    Net, temporal = ns["Net"], load_temporal(ESC)["temporal_feats"]
    t0 = time.time()
    net = Net(n_frames=40, tau_m=20.0, seed=args.seed)

    def feats(w):
        return np.concatenate([net.run(w), temporal(w, n_frames=40)])

    F_esc = np.array([feats(w) for w in W_esc])
    per_class_pool, seen = {}, set()
    for c in CLASSES:
        cc = sorted(k for k, v in info.items() if c in v and k not in seen)[:64]
        per_class_pool[c] = cc
        seen |= set(cc)
    F_fsd = np.array([feats(load_wav(POOL / rel[k]))
                      for c in CLASSES for k in per_class_pool[c]])
    print(f"特征就绪 {time.time()-t0:.0f}s")

    out = {}
    for n in (5, 10, 20, 30):
        # ESC：前 n 条训练，其余测试
        tr_idx, te_idx = [], []
        for ci, c in enumerate(CLASSES):
            base = ci * 40
            tr_idx += list(range(base, base + n))
            te_idx += list(range(base + n, base + 40))
        Ytr = np.eye(len(CLASSES), dtype=np.float32)[np.array(tr_idx) // 40]
        pred = train_predict(F_esc[tr_idx], Ytr, F_esc[te_idx])
        esc_acc = float(np.mean(pred == np.array(te_idx) // 40))

        # FSD：每类 n 条（多热），测试同一批 ESC 留出
        sel = [i for ci, c in enumerate(CLASSES) for i in range(ci * 64, ci * 64 + n)]
        Yf = np.zeros((len(sel), len(CLASSES)), dtype=np.float32)
        for j, i in enumerate(sel):
            c = CLASSES[i // 64]
            Yf[j, CLASSES.index(c)] = 1.0
        pf = train_predict(F_fsd[sel], Yf, F_esc[te_idx])
        fsd_acc = float(np.mean(pf == np.array(te_idx) // 40))

        print(f"每类 {n:2d}（训练 {n*10:3d} 条，测试 {len(te_idx):3d} 条）  "
              f"ESC训练 {esc_acc:.3f}   FSD训练 {fsd_acc:.3f}")
        out[f"{n}"] = {"n_train": n * 10, "n_test": len(te_idx),
                       "esc_trained": round(esc_acc, 4), "fsd_trained": round(fsd_acc, 4)}

    (ROOT / "runs" / "sample_efficiency.json").write_text(
        json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print("\n→ runs/sample_efficiency.json")


if __name__ == "__main__":
    main()
