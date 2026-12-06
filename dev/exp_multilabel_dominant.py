"""把「混合（多标签）数据」当主体、ESC 单标签只做补充。

之前都是 ESC 主导（每类 40）+ FSD 少量补充，结果是掉点。
这次反转配比：FSD 多标签片段当主力，ESC 单标签只留一部分。

每类 FSD 上限 = 64（受 sneezing 只有 64 条限制，保证 10 类数量一致）。

配置（都在 ESC-50 的 10 类上测，分组 5 折，seed 1）：
  A esc40          只用 ESC，每类 40（基线）
  B fsd64          FSD 多标签，每类 64，无 ESC
  C fsd64+esc20    FSD 64 + ESC 20（混合主导，单标签补充）
  D fsd64+esc40    FSD 64 + ESC 40（全保留）

用法：python dev/exp_multilabel_dominant.py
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

from scipy.io import wavfile                               # noqa: E402
from scipy.signal import resample_poly                     # noqa: E402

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
    ap.add_argument("--fsd-per-class", type=int, default=64, dest="fsd_per_class")
    ap.add_argument("--seed", type=int, default=1)
    args = ap.parse_args()

    import csv
    rows = list(csv.DictReader(open(ESC / "meta" / "esc50.csv", encoding="utf-8")))
    esc = {c: [ESC / "audio" / r["filename"] for r in rows if r["category"] == c]
           for c in CLASSES}

    man = [json.loads(l) for l in
           (POOL / "manifest.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    by_file: dict[str, dict] = {}
    for r in man:
        if r["source"] != "fsd50k":
            continue
        key = Path(r["path"]).name
        d = by_file.setdefault(key, {"path": r["path"], "labels": set()})
        d["labels"] = {FSD2ESC[l] for l in r["orig_labels"] if l in FSD2ESC}

    rng = np.random.default_rng(0)
    fsd_pick = []
    for c in CLASSES:
        cand = [v for v in by_file.values() if c in v["labels"]]
        n = min(args.fsd_per_class, len(cand))
        for i in rng.choice(len(cand), n, replace=False):
            v = cand[i]
            fsd_pick.append((POOL / v["path"], set(v["labels"])))
        print(f"  {c}: FSD 可用 {len(cand)} 条，取 {n}")
    print(f"FSD 合计 {len(fsd_pick)} 条")

    ns = load_snn(ESC)
    net = ns["Net"](seed=args.seed)
    temporal = load_temporal(ESC)["temporal_feats"]
    cache = {}

    def feat(p: Path) -> np.ndarray:
        if p not in cache:
            w = load_wav(p)
            cache[p] = np.concatenate([net.run(w), temporal(w)])
        return cache[p]

    t0 = time.time()
    X_fsd = np.array([feat(p) for p, _ in fsd_pick])
    Y_fsd = np.zeros((len(fsd_pick), len(CLASSES)), dtype=np.float32)
    for i, (_, labs) in enumerate(fsd_pick):
        for c in labs:
            if c in CLASSES:
                Y_fsd[i, CLASSES.index(c)] = 1.0
    X_esc = np.array([feat(p) for c in CLASSES for p in esc[c]])
    y_esc = np.array([i for i, c in enumerate(CLASSES) for _ in esc[c]])
    print(f"特征就绪 {time.time()-t0:.0f}s（FSD {len(X_fsd)} / ESC {len(X_esc)}）")

    n_e = len(X_esc)
    idx = np.random.default_rng(42).permutation(n_e)
    parts = np.array_split(idx, 5)

    def run(name, esc_per_class):
        accs, per = [], np.zeros(len(CLASSES))
        # 完整矩阵：前 n_e 行是 ESC，后面是 FSD；测试索引始终指向前 n_e 行，不会错位
        F = np.vstack([X_esc, X_fsd])
        Y = np.zeros((len(F), len(CLASSES)), dtype=np.float32)
        Y[:n_e] = np.eye(len(CLASSES), dtype=np.float32)[y_esc]
        Y[n_e:] = Y_fsd
        for f in range(5):
            te = parts[f]
            tr = np.concatenate([parts[j] for j in range(5) if j != f])
            tr_esc = tr[(tr % 40) < esc_per_class] if esc_per_class < 40 else tr
            tr_idx = np.concatenate([tr_esc, np.arange(n_e, len(F))])
            a, pc = mlp_ml_eval(F, Y, [(tr_idx, te)], len(CLASSES), epochs=200)
            accs.append(a[0])
            per += pc / 5
        print(f"{name:16s} acc {np.mean(accs):.3f}  "
              + " ".join(f"{CLASSES[i][:5]}={per[i]:.2f}" for i in range(len(CLASSES))))
        return {"acc": round(float(np.mean(accs)), 4),
                "per_class": [round(float(v), 3) for v in per]}

    out = {}
    out["A_esc40"] = run("A esc40", 40)
    out["B_fsd64"] = run("B fsd64", 0)
    out["C_fsd64_esc20"] = run("C fsd64+esc20", 20)
    out["D_fsd64_esc40"] = run("D fsd64+esc40", 40)

    (ROOT / "runs" / "multilabel_dominant.json").write_text(
        json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print("\n→ runs/multilabel_dominant.json")


if __name__ == "__main__":
    main()
