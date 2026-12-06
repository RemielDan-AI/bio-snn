"""多标签「整表扩充」实验：给 10 类各加同量的 FSD50K 片段，用多标签 BCE 训练。

和之前的「替换狗叫」不同：这里是**每类都加**（避免类别不平衡），且 FSD 片段保留它的
全部映射标签（例如「雨+雷」片段同时给 rain 和 thunderstorm 打 1），让 BCE 去表达。

三种配置（ESC 10 类 × 40 做测试，分组 5 折，seed 1）：
  A esc_only     只用 ESC
  B single_hot   FSD 片段只用「第一个命中的标签」（等价旧做法）
  C multi_hot    FSD 片段用全部映射标签（多标签 BCE）

用法：python dev/exp_multilabel_expand.py --per-class 40 --add 40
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
from run_eval import load_snn, load_temporal, mlp_eval, mlp_ml_eval  # noqa: E402

from scipy.io import wavfile                                       # noqa: E402
from scipy.signal import resample_poly                             # noqa: E402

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
    ap.add_argument("--per-class", type=int, default=40, dest="per_class")
    ap.add_argument("--add", type=int, default=40, help="每类从 FSD 加多少条")
    ap.add_argument("--seed", type=int, default=1)
    args = ap.parse_args()

    import csv
    rows = list(csv.DictReader(open(ESC / "meta" / "esc50.csv", encoding="utf-8")))
    esc = {c: [ESC / "audio" / r["filename"] for r in rows if r["category"] == c]
           for c in CLASSES}

    man = [json.loads(l) for l in
           (POOL / "manifest.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    by_file = defaultdict(lambda: {"path": None, "labels": set()})
    for r in man:
        if r["source"] != "fsd50k":
            continue
        key = Path(r["path"]).name
        by_file[key]["path"] = r["path"]
        prim = None
        for lab in r["orig_labels"]:
            if lab in FSD2ESC:
                by_file[key]["labels"].add(FSD2ESC[lab])
                if prim is None:
                    prim = FSD2ESC[lab]
        by_file[key]["primary"] = prim

    rng = np.random.default_rng(0)
    picked = []            # (path, set(labels), primary)
    for c in CLASSES:
        cand = [v for v in by_file.values() if c in v["labels"]]
        if not cand:
            print(f"  {c}: FSD 里没有可用片段")
            continue
        chosen = rng.choice(len(cand), min(args.add, len(cand)), replace=False)
        for i in chosen:
            v = cand[i]
            picked.append((POOL / v["path"], set(v["labels"]), v["primary"]))
    print(f"每类加 {args.add} 条：实际取 {len(picked)} 条 FSD 片段")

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
    X_esc = np.array([feat(p) for c in CLASSES for p in esc[c][:args.per_class]])
    y_esc = np.array([i for i, c in enumerate(CLASSES) for _ in esc[c][:args.per_class]])
    X_add = np.array([feat(p) for p, _, _ in picked])
    print(f"特征就绪 {time.time()-t0:.0f}s（ESC {len(X_esc)} + FSD {len(X_add)}）")

    idx = np.random.default_rng(42).permutation(len(X_esc))
    parts = np.array_split(idx, 5)
    n_e = len(X_esc)

    def run(name, add_targets):
        accs, per = [], np.zeros(len(CLASSES))
        for f in range(5):
            te = parts[f]
            tr = np.concatenate([parts[j] for j in range(5) if j != f])
            if add_targets is None:
                X, Y = X_esc, np.eye(len(CLASSES), dtype=np.float32)[y_esc]
                splits = [(tr, te)]
            else:
                X = np.vstack([X_esc, X_add])
                Y = np.zeros((len(X), len(CLASSES)), dtype=np.float32)
                Y[:n_e] = np.eye(len(CLASSES), dtype=np.float32)[y_esc]
                Y[n_e:] = add_targets
                splits = [(np.concatenate([tr, np.arange(n_e, len(X))]), te)]
            a, pc = mlp_ml_eval(X, Y, splits, len(CLASSES), epochs=200)
            accs.append(a[0])
            per += pc / 5
        print(f"{name:12s} acc {np.mean(accs):.3f}  "
              + " ".join(f"{CLASSES[i][:5]}={per[i]:.2f}" for i in range(len(CLASSES))))
        return {"acc": round(float(np.mean(accs)), 4),
                "per_class": [round(float(v), 3) for v in per]}

    out = {}
    out["A_esc_only"] = run("A 只用ESC", None)
    single = np.zeros((len(picked), len(CLASSES)), dtype=np.float32)
    for i, (_, _, prim) in enumerate(picked):
        if prim in CLASSES:
            single[i, CLASSES.index(prim)] = 1.0
    out["B_single_hot"] = run("B 单标签", single)
    multi = np.zeros((len(picked), len(CLASSES)), dtype=np.float32)
    for i, (_, labs, prim) in enumerate(picked):
        for c in labs:
            if c in CLASSES:
                multi[i, CLASSES.index(c)] = 1.0
        if multi[i].sum() == 0 and prim in CLASSES:
            multi[i, CLASSES.index(prim)] = 1.0
    out["C_multi_hot"] = run("C 多标签", multi)

    (ROOT / "runs" / "multilabel_expand.json").write_text(
        json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print("\n→ runs/multilabel_expand.json")


if __name__ == "__main__":
    main()
