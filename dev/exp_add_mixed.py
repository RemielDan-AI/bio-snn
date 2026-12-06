"""只加「混合（多标签）样本」，扫数量：每类 +0/5/10/20/40/64，看 ESC 准确率怎么走。

设置：ESC-50 10 类 × 40 做测试（分组 5 折），训练 = ESC 训练折 + 若干 FSD 多标签片段（多热标签），
读出层多标签 BCE，n_frames=40（新默认）。

用法：python dev/exp_add_mixed.py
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
    ap.add_argument("--sweep", default="0,5,10,20,40,64")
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

    rng = np.random.default_rng(0)
    pick = []          # (key, labels)
    for c in CLASSES:
        cand = sorted(k for k, v in info.items() if c in v)
        rng.shuffle(cand)
        for k in cand[:64]:
            if all(k != p[0] for p in pick):
                pick.append((k, info[k]))
    print(f"每类最多 64 条，去重后共 {len(pick)} 条混合样本")

    ns = load_snn(ESC)
    Net, temporal = ns["Net"], load_temporal(ESC)["temporal_feats"]

    t0 = time.time()
    net = Net(n_frames=40, tau_m=20.0, seed=args.seed)

    def feats(w):
        return np.concatenate([net.run(w), temporal(w, n_frames=40)])

    F_esc = np.array([feats(w) for w in W_esc])
    F_add = np.array([feats(load_wav(POOL / rel[k])) for k, _ in pick])
    Y_add = np.zeros((len(pick), len(CLASSES)), dtype=np.float32)
    for i, (_, labs) in enumerate(pick):
        for c in labs:
            Y_add[i, CLASSES.index(c)] = 1.0
    print(f"特征就绪 {time.time()-t0:.0f}s（ESC {len(F_esc)} + 混合 {len(F_add)}）")

    n_e = len(F_esc)
    Y_esc = np.eye(len(CLASSES), dtype=np.float32)[y_esc]
    idx = np.random.default_rng(42).permutation(n_e)
    parts = np.array_split(idx, 5)

    out = {}
    for add_per_class in [int(x) for x in args.sweep.split(",")]:
        n_add = min(add_per_class * len(CLASSES), len(F_add))
        Xa, Ya = F_add[:n_add], Y_add[:n_add]
        F = np.vstack([F_esc, Xa]) if n_add else F_esc
        Y = np.vstack([Y_esc, Ya]) if n_add else Y_esc
        accs, per = [], np.zeros(len(CLASSES))
        for f in range(5):
            tr = np.concatenate([parts[j] for j in range(5) if j != f])
            if n_add:
                tr = np.concatenate([tr, np.arange(n_e, len(F))])
            a, pc = mlp_ml_eval(F, Y, [(tr, parts[f])], len(CLASSES), epochs=200)
            accs.append(a[0])
            per += pc / 5
        out[f"+{add_per_class}"] = {"acc": round(float(np.mean(accs)), 4),
                                    "std": round(float(np.std(accs)), 4),
                                    "per_class": [round(float(v), 3) for v in per]}
        print(f"每类 +{add_per_class:3d}（共 {n_add:4d} 条）  ESC {np.mean(accs):.3f} ± "
              f"{np.std(accs):.3f}  " + " ".join(f"{CLASSES[i][:4]}={per[i]:.2f}"
                                                for i in range(len(CLASSES))))

    (ROOT / "runs" / "add_mixed.json").write_text(
        json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print("\n→ runs/add_mixed.json")


if __name__ == "__main__":
    main()
