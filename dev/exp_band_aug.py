"""带宽/设备不变性增强：能不能把 FSD / US8K 上的天花板（0.62 / 0.66）抬起来。

三条可试的手段（都不改原 SNN，只在特征/波形层做）：
  1. 带宽增强：训练时随机把音频降到 4k / 5.5k / 8k 再升回 8k（模拟不同设备/采样率）
  2. 增益抖动：±6 dB
  3. 特征逐样本 L2 归一化（抹掉整体能量差异）

评估：ESC 折内准确率 + FSD 留出 200 条命中率 + US8K 抽样命中率。

用法：python dev/exp_band_aug.py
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
US8K = ROOT / "data" / "us8k_wav"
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
US8K2ESC = {"dog_bark": "dog", "siren": "siren", "car_horn": "car_horn"}


def load_wav(p: Path) -> np.ndarray:
    fs, x = wavfile.read(p)
    x = x.astype(np.float32)
    if x.ndim > 1:
        x = x.mean(1)
    if fs != SR:
        g = np.gcd(SR, fs)
        x = resample_poly(x, SR // g, fs // g)
    return x / (np.abs(x).max() + 1e-9)


def bandlimit(x: np.ndarray, target_khz: float, rng: np.random.Generator) -> np.ndarray:
    """降到 target 再升回 8k，模拟窄带设备。"""
    target = int(target_khz * 1000)
    if target >= SR:
        return x
    down = resample_poly(x, target // 1000, SR // 1000) if (SR % 1000 == 0) else x
    up = resample_poly(down, SR // 1000, target // 1000)
    return up[: len(x)] if len(up) >= len(x) else np.pad(up, (0, len(x) - len(up)))


def bce_train_eval(F_tr, Y_tr, F_es, y_es, F_fsd, labs_fsd, F_us8k, y_us8k, seed=1):
    torch.manual_seed(seed)
    mu, sd = F_tr.mean(0), F_tr.std(0) + 1e-6
    A = torch.tensor((F_tr - mu) / sd, dtype=torch.float32)
    yt = torch.tensor(Y_tr, dtype=torch.float32)
    net = nn.Sequential(nn.Linear(A.shape[1], 128), nn.ReLU(), nn.Dropout(0.2),
                        nn.Linear(128, len(CLASSES)))
    opt = torch.optim.Adam(net.parameters(), lr=1e-3, weight_decay=1e-4)
    lossf = nn.BCEWithLogitsLoss()
    for _ in range(200):
        perm = torch.randperm(len(A))
        for i in range(0, len(perm), 64):
            idx = perm[i:i + 64]
            loss = lossf(net(A[idx]), yt[idx])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
    net.eval()

    def predict(F):
        with torch.no_grad():
            return torch.sigmoid(net(torch.tensor((F - mu) / sd,
                                                  dtype=torch.float32))).argmax(1).numpy()

    esc_acc = float(np.mean(predict(F_es) == y_es)) if F_es is not None else float("nan")
    fsd_hit = float(np.mean([CLASSES[p] in l for p, l in zip(predict(F_fsd), labs_fsd)])) \
        if F_fsd is not None and len(F_fsd) else float("nan")
    us_acc = float(np.mean(predict(F_us8k) == y_us8k)) if F_us8k is not None and len(y_us8k) else float("nan")
    return esc_acc, fsd_hit, us_acc


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--us8k-per-class", type=int, default=20, dest="us8k_per_class")
    args = ap.parse_args()
    rng = np.random.default_rng(0)

    import csv
    rows = list(csv.DictReader(open(ESC / "meta" / "esc50.csv", encoding="utf-8")))
    esc = {c: [ESC / "audio" / r["filename"] for r in rows if r["category"] == c]
           for c in CLASSES}

    man = [json.loads(l) for l in
           (POOL / "manifest.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    by_file: dict[str, set] = defaultdict(set)
    for r in man:
        if r["source"] == "fsd50k":
            by_file[Path(r["path"]).name] |= {FSD2ESC[l] for l in r["orig_labels"] if l in FSD2ESC}
    rel = {}
    for r in man:
        if r["source"] == "fsd50k":
            rel.setdefault(Path(r["path"]).name, r["path"])
    cand = sorted(k for k, v in by_file.items() if v)
    rng.shuffle(cand)
    fsd_test = [k for k in cand[-200:] if k in rel]
    labs_fsd = [by_file[k] for k in fsd_test]
    FSD_PATHS = [POOL / rel[k] for k in fsd_test]

    us_rows = [json.loads(l) for l in (US8K / "labels.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    us_by = defaultdict(list)
    for r in us_rows:
        if r["label"] in US8K2ESC and US8K2ESC[r["label"]] in CLASSES:
            us_by[US8K2ESC[r["label"]]].append(US8K / r["path"])
    us_paths, us_labels = [], []
    for i, c in enumerate(CLASSES):
        if c in us_by:
            pick = us_by[c][: args.us8k_per_class]
            us_paths += pick
            us_labels += [i] * len(pick)

    ns = load_snn(ESC)
    net = ns["Net"](seed=args.seed)
    temporal = load_temporal(ESC)["temporal_feats"]

    def feat(w: np.ndarray) -> np.ndarray:
        return np.concatenate([net.run(w), temporal(w)])

    def aug_wav(w: np.ndarray, mode: str) -> np.ndarray:
        if mode == "none":
            return w
        if mode == "band":
            khz = float(rng.choice([4.0, 5.5]))
            w = bandlimit(w, khz, rng)
        elif mode == "gain":
            w = w * (10 ** (rng.uniform(-6, 6) / 20))
        elif mode == "both":
            w = bandlimit(w, float(rng.choice([4.0, 5.5])), rng)
            w = w * (10 ** (rng.uniform(-6, 6) / 20))
        return w

    t0 = time.time()
    X_esc, y_esc = [], []
    X_esc_aug, y_esc_aug = [], []
    for i, c in enumerate(CLASSES):
        for p in esc[c]:
            w = load_wav(p)
            X_esc.append(feat(w))
            y_esc.append(i)
    X_esc = np.array(X_esc)
    y_esc = np.array(y_esc)
    X_aug_cache = {}
    for mode in ("band", "both"):
        t1 = time.time()
        arr = []
        for i, cls in enumerate([c for c in CLASSES for _ in esc[c]]):
            pass
        arr = []
        for c in CLASSES:
            for p in esc[c]:
                arr.append(feat(aug_wav(load_wav(p), mode)))
        X_aug_cache[mode] = np.array(arr)
        print(f"  增强特征 {mode}: {X_aug_cache[mode].shape} 用时 {time.time()-t1:.0f}s")
    X_fsd = np.array([feat(load_wav(p)) for p in FSD_PATHS])
    X_us = np.array([feat(load_wav(p)) for p in us_paths])
    print(f"特征就绪 {time.time()-t0:.0f}s  ESC {X_esc.shape} FSD {len(X_fsd)} US8K {len(X_us)}")

    idx = np.random.default_rng(42).permutation(len(X_esc))
    parts = np.array_split(idx, 5)

    def run(name, aug_mode, do_norm):
        esc_accs, fsd_hits, us_accs = [], [], []
        for f in range(5):
            te, tr = parts[f], np.concatenate([parts[j] for j in range(5) if j != f])
            Ftr_list, ytr_list = [X_esc[tr]], [y_esc[tr]]
            if aug_mode != "none":
                Ftr_list.append(X_aug_cache[aug_mode][tr])
                ytr_list.append(y_esc[tr])
            Ftr = np.vstack(Ftr_list)
            ytr = np.concatenate(ytr_list)
            if do_norm:
                Ftr = Ftr / (np.linalg.norm(Ftr, axis=1, keepdims=True) + 1e-6)
                Fes = X_esc[te] / (np.linalg.norm(X_esc[te], axis=1, keepdims=True) + 1e-6)
                Ffsd = X_fsd / (np.linalg.norm(X_fsd, axis=1, keepdims=True) + 1e-6)
                Fus = X_us / (np.linalg.norm(X_us, axis=1, keepdims=True) + 1e-6)
            else:
                Fes, Ffsd, Fus = X_esc[te], X_fsd, X_us
            Y = np.eye(len(CLASSES), dtype=np.float32)[ytr]
            e, fs_, u = bce_train_eval(Ftr, Y, Fes, y_esc[te], Ffsd, labs_fsd, Fus, np.array(us_labels))
            esc_accs.append(e)
            fsd_hits.append(fs_)
            us_accs.append(u)
        print(f"{name:18s} ESC {np.mean(esc_accs):.3f}  FSD {np.nanmean(fsd_hits):.3f}  "
              f"US8K {np.nanmean(us_accs):.3f}   ({time.time()-t0:.0f}s)")
        return {"esc": round(float(np.mean(esc_accs)), 4),
                "fsd": round(float(np.nanmean(fsd_hits)), 4),
                "us8k": round(float(np.nanmean(us_accs)), 4)}

    out = {}
    out["base"] = run("基线", "none", False)
    out["band"] = run("带宽增强", "band", False)
    out["both_aug"] = run("带宽+增益", "both", False)
    out["norm"] = run("逐样本L2归一化", "none", True)
    out["band_norm"] = run("带宽+L2", "band", True)

    (ROOT / "runs" / "band_aug.json").write_text(
        json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print("\n→ runs/band_aug.json")


if __name__ == "__main__":
    main()
