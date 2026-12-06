"""只用混合（多标签 FSD）样本训练，扫数量：每类 5/10/20/40/64，测 ESC-50 全部 400 条。

训练集里**完全没有 ESC 单标签样本**（之前的做法是 ESC + 补充；这次反过来）。

用法：python dev/exp_mixed_only.py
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
    ap.add_argument("--sweep", default="5,10,20,40,64")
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
        info.setdefault(key, set())
        info[key] |= {FSD2ESC[l] for l in r["orig_labels"] if l in FSD2ESC}
    cand = [k for k, v in info.items() if v]
    cand.sort()

    ns = load_snn(ESC)
    Net, temporal = ns["Net"], load_temporal(ESC)["temporal_feats"]

    t0 = time.time()
    net = Net(n_frames=40, tau_m=20.0, seed=args.seed)

    def feats(w):
        return np.concatenate([net.run(w), temporal(w, n_frames=40)])

    F_esc = np.array([feats(w) for w in W_esc])
    # 每类取前 64 条（按文件名排序稳定），去重
    picks, seen = [], set()
    per_class_pool = {}
    for c in CLASSES:
        cc = [k for k in cand if c in info[k] and k not in seen]
        per_class_pool[c] = cc[:64]
        for k in per_class_pool[c]:
            seen.add(k)
            picks.append(k)
    print(f"混合样本池：{len(picks)} 条，" +
          " ".join(f"{c}={len(v)}" for c, v in per_class_pool.items()))

    F_add = np.array([feats(load_wav(POOL / rel[k])) for k in picks])
    Y_add = np.zeros((len(picks), len(CLASSES)), dtype=np.float32)
    for i, k in enumerate(picks):
        for c in info[k]:
            Y_add[i, CLASSES.index(c)] = 1.0
    print(f"特征就绪 {time.time()-t0:.0f}s（ESC {len(F_esc)} / 混合 {len(F_add)}）")

    Y_esc = np.eye(len(CLASSES), dtype=np.float32)[y_esc]
    out = {}
    for n_per in [int(x) for x in args.sweep.split(",")]:
        # 每类取 n_per 条
        sel = []
        for c in CLASSES:
            sel += [k for k in per_class_pool[c][:n_per]]
        idx = [i for i, k in enumerate(picks) if k in set(sel)]
        F = F_add[idx]
        Y = Y_add[idx]
        # 测试集 = 全部 400 条 ESC（训练里没有 ESC）
        import torch
        import torch.nn as nn

        torch.manual_seed(1000)
        mu, sd = F.mean(0), F.std(0) + 1e-6
        A = torch.tensor((F - mu) / sd, dtype=torch.float32)
        yt = torch.tensor(Y, dtype=torch.float32)
        model = nn.Sequential(nn.Linear(A.shape[1], 128), nn.ReLU(), nn.Dropout(0.2),
                              nn.Linear(128, len(CLASSES)))
        opt = torch.optim.Adam(model.parameters(), lr=1e-3, weight_decay=1e-4)
        lossf = nn.BCEWithLogitsLoss()
        for _ in range(300):
            perm = torch.randperm(len(A))
            for i in range(0, len(perm), 64):
                ii = perm[i:i + 64]
                loss = lossf(model(A[ii]), yt[ii])
                opt.zero_grad(set_to_none=True)
                loss.backward()
                opt.step()
        model.eval()
        with torch.no_grad():
            pred = torch.sigmoid(model(torch.tensor((F_esc - mu) / sd,
                                                    dtype=torch.float32))).argmax(1).numpy()
        acc = float(np.mean(pred == y_esc))
        per = np.array([np.mean(pred[y_esc == c] == c) for c in range(len(CLASSES))])
        out[f"{n_per}"] = {"n_train": len(F), "acc": round(acc, 4),
                           "per_class": [round(float(v), 3) for v in per]}
        print(f"每类 {n_per:3d}（训练 {len(F):4d} 条）  ESC {acc:.3f}  " +
              " ".join(f"{CLASSES[i][:4]}={per[i]:.2f}" for i in range(len(CLASSES))))

    (ROOT / "runs" / "mixed_only.json").write_text(
        json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print("\n→ runs/mixed_only.json")


if __name__ == "__main__":
    main()
