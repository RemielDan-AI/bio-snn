"""对照实验：狗叫这一类，用「ESC-50 单标签」vs「FSD50K 多标签」vs「两者混合」，数量固定 40。

目的：判断之前「换成多标签样本后能力下降」是因为**类型不对**（多标签带别的声音）
还是**数量不对**（样本数变了）。这里把狗叫固定成 40 条，其余 9 类完全不动。

三种配置：
  A  esc40   ：40 条 ESC-50 狗叫（基线）
  B  mix20_20：20 条 ESC + 20 条 FSD50K（同数量，混合类型）
  C  fsd40   ：40 条 FSD50K 多标签狗叫（同数量，纯多标签）

评估：分组 5 折（按原始样本切，避免副本泄漏），MLP(128) + 时间特征，seed 1。

用法：
  python dev/exp_dog_mix.py
  python dev/exp_dog_mix.py --configs A,B,C --per-class 40
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "dev"))
from run_eval import load_snn, load_temporal, mlp_eval  # noqa: E402

from scipy.io import wavfile                         # noqa: E402
from scipy.signal import resample_poly               # noqa: E402

ESC = ROOT.parent / "audio-cnn" / "data" / "ESC-50-master"
POOL_DOG = ROOT / "data" / "pool" / "fsd50k" / "dog"
SR = 8000
CLASSES = ["dog", "rain", "sea_waves", "crying_baby", "clock_tick",
           "sneezing", "rooster", "crackling_fire", "chirping_birds", "thunderstorm"]


def load_wav(path: Path) -> np.ndarray:
    fs, x = wavfile.read(path)
    x = x.astype(np.float32)
    if x.ndim > 1:
        x = x.mean(1)
    if fs != SR:
        g = np.gcd(SR, fs)
        x = resample_poly(x, SR // g, fs // g)
    return x / (np.abs(x).max() + 1e-9)


def esc_rows():
    import csv
    rows = list(csv.DictReader(open(ESC / "meta" / "esc50.csv", encoding="utf-8")))
    by = {c: [] for c in CLASSES}
    for r in rows:
        if r["category"] in CLASSES:
            by[r["category"]].append(ESC / "audio" / r["filename"])
    return by


def build_items(config: str, per_class: int, rng: np.random.Generator):
    by = esc_rows()
    fsd_dog = sorted(POOL_DOG.glob("*.wav"))
    items = []           # (path, class_idx, oid)
    oid = 0
    for ci, c in enumerate(CLASSES):
        if c == "dog":
            if config == "esc40":
                picks = by["dog"][:per_class]
            elif config == "mix20_20":
                n_fsd = per_class // 2
                picks = by["dog"][:per_class - n_fsd] + list(
                    rng.choice(fsd_dog, n_fsd, replace=False))
            elif config == "fsd40":
                picks = list(rng.choice(fsd_dog, per_class, replace=False))
            elif config == "esc_fsd_add":
                picks = by["dog"][:per_class] + list(
                    rng.choice(fsd_dog, per_class, replace=False))
            else:
                raise ValueError(config)
        else:
            picks = by[c][:per_class]
        for p in picks:
            items.append((p, ci, oid))
            oid += 1
    return items


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--configs", default="A,B,C")
    ap.add_argument("--per-class", type=int, default=40, dest="per_class")
    ap.add_argument("--seed", type=int, default=1)
    args = ap.parse_args()

    ns = load_snn(ESC)
    Net = ns["Net"]
    temporal = load_temporal(ESC)["temporal_feats"]

    names = {"A": "esc40", "B": "mix20_20", "C": "fsd40", "D": "esc_fsd_add"}
    results = {}
    for key in [k.strip().upper() for k in args.configs.split(",")]:
        cfg = names[key]
        rng = np.random.default_rng(0)
        items = build_items(cfg, args.per_class, rng)
        X = [load_wav(p) for p, _, _ in items]
        Y = np.array([ci for _, ci, _ in items])
        OID = np.array([o for _, _, o in items])

        t0 = __import__("time").time()
        net = Net(seed=args.seed)
        F = np.array([net.run(w) for w in X])
        F = np.concatenate([F, np.array([temporal(w) for w in X])], axis=1)

        # 分组 5 折：按原始样本
        uniq = np.unique(OID)
        idx = np.random.default_rng(42).permutation(uniq)
        parts = np.array_split(idx, 5)
        splits = []
        for f in range(5):
            te_ids = set(parts[f].tolist())
            tr_ids = set(np.concatenate([parts[j] for j in range(5) if j != f]).tolist())
            splits.append((np.where([o in tr_ids for o in OID])[0],
                           np.where([o in te_ids for o in OID])[0]))
        accs, pc = mlp_eval(F, Y, splits, len(CLASSES), epochs=200)
        mean, sd = float(np.mean(accs)), float(np.std(accs))
        dt = __import__("time").time() - t0
        results[cfg] = {"acc": round(mean, 4), "std": round(sd, 4),
                        "per_class": [round(float(v), 3) for v in pc], "secs": round(dt, 1)}
        print(f"{cfg:10s} n={len(items)}  acc {mean:.3f} ± {sd:.3f}  "
              f"dog {pc[0]:.2f}  ({dt:.0f}s)")

    print(f"\n{'配置':12s} {'总体':>8s} {'dog':>6s} " +
          " ".join(f"{c[:6]:>7s}" for c in CLASSES[1:]))
    for cfg, r in results.items():
        print(f"{cfg:12s} {r['acc']:8.3f} {r['per_class'][0]:6.2f} " +
              " ".join(f"{v:7.2f}" for v in r["per_class"][1:]))

    out = ROOT / "runs" / "dog_mix.json"
    out.write_text(json.dumps({"per_class": args.per_class, "seed": args.seed,
                               "results": results}, ensure_ascii=False, indent=2),
                   encoding="utf-8")
    print(f"\n→ {out}")


if __name__ == "__main__":
    main()
