"""在 UrbanSound8K 上评估 bio-snn（真·城市声音，8732 条，10 类，官方 10 折）。

和 ESC-50 不同的地方：样本更长、背景更脏、类别不平衡（car_horn 429、gun_shot 374 vs 其他 1000）。

用法：
  python dev/eval_us8k.py --per-class 200 --seed 1
  python dev/eval_us8k.py --per-class 100 --readout ridge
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
from run_eval import load_snn, load_temporal, mlp_eval, mlp_ml_eval, ridge_eval  # noqa: E402

from scipy.io import wavfile                       # noqa: E402
from scipy.signal import resample_poly             # noqa: E402

US8K = ROOT / "data" / "us8k_wav"
SR = 8000


def load_wav(path: Path) -> np.ndarray:
    fs, x = wavfile.read(path)
    x = x.astype(np.float32)
    if x.ndim > 1:
        x = x.mean(1)
    if fs != SR:
        g = np.gcd(SR, fs)
        x = resample_poly(x, SR // g, fs // g)
    return x / (np.abs(x).max() + 1e-9)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--per-class", type=int, default=200, dest="per_class")
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--readout", default="mlp_ml", choices=["ridge", "mlp", "mlp_ml"])
    ap.add_argument("--temporal", action="store_true", default=True,
                    help="默认开启（MLP+时间是最优组合）")
    ap.add_argument("--no-temporal", action="store_false", dest="temporal")
    ap.add_argument("--mlp-epochs", type=int, default=100, dest="mlp_epochs")
    ap.add_argument("--tag", default="us8k")
    args = ap.parse_args()

    man = US8K / "labels.jsonl"
    if not man.exists():
        raise SystemExit(f"缺 {man}，先跑 dev/parquet_to_wav.py --dataset urbansound8k")
    rows = [json.loads(l) for l in man.read_text(encoding="utf-8").splitlines() if l.strip()]
    by_class = defaultdict(list)
    for r in rows:
        by_class[r["label"]].append(r)
    classes = sorted(by_class)
    rng = np.random.default_rng(0)

    print(f"US8K：{len(rows)} 条，{len(classes)} 类；每类取 {args.per_class}")
    X, Y, FOLD = [], [], []
    for ci, c in enumerate(classes):
        subset = by_class[c][: args.per_class]
        for r in subset:
            X.append(load_wav(US8K / r["path"]))
            Y.append(ci)
            FOLD.append(int(r.get("fold", 1)))
    Y, FOLD = np.array(Y), np.array(FOLD)
    print(f"评估样本 {len(X)} 条，官方折分布 {dict(zip(*np.unique(FOLD, return_counts=True)))}")

    ns = load_snn(ROOT.parent / "audio-cnn" / "data" / "ESC-50-master")
    Net = ns["Net"]
    temporal = load_temporal(ROOT.parent / "audio-cnn" / "data" / "ESC-50-master")["temporal_feats"]

    t0 = time.time()
    net = Net(n_frames=40, tau_m=20.0, seed=args.seed)
    F = np.array([net.run(w) for w in X])
    if args.temporal:
        FT = np.array([temporal(w, n_frames=40) for w in X])
        F = np.concatenate([F, FT], axis=1)
    print(f"特征 {F.shape} 用时 {time.time()-t0:.1f}s")

    accs, pc_total = [], np.zeros(len(classes))
    for fold in sorted(set(FOLD.tolist())):
        te = np.where(FOLD == fold)[0]
        tr = np.where(FOLD != fold)[0]
        if args.readout == "mlp_ml":
            Ysoft = np.eye(len(classes), dtype=np.float32)[Y]
            a, pc = mlp_ml_eval(F, Ysoft, [(tr, te)], len(classes), epochs=args.mlp_epochs)
        elif args.readout == "mlp":
            a, pc = mlp_eval(F, Y, [(tr, te)], len(classes), epochs=args.mlp_epochs)
        else:
            a, pc = ridge_eval(F, Y, [(tr, te)], len(classes), top_k=F.shape[1])
        accs.append(a[0])
        pc_total += pc / len(set(FOLD.tolist()))
        print(f"  fold {fold}: {a[0]:.3f}")

    print(f"\nUS8K 10 折：{np.mean(accs):.3f} ± {np.std(accs):.3f}  （seed {args.seed}，"
          f"{args.readout}{'+temporal' if args.temporal else ''}）")
    print("  每类：" + " ".join(f"{classes[i][:10]}={pc_total[i]:.2f}" for i in range(len(classes))))
    rec = {"time": time.strftime("%Y-%m-%d %H:%M:%S"), "tag": args.tag, "dataset": "us8k",
           "seed": args.seed, "per_class": args.per_class, "readout": args.readout,
           "temporal": args.temporal, "n": len(X), "acc_mean": round(float(np.mean(accs)), 4),
           "acc_std": round(float(np.std(accs)), 4),
           "per_class": [round(float(v), 3) for v in pc_total]}
    with open(ROOT / "dev" / "results.jsonl", "a", encoding="utf-8") as f:
        f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    print("→ dev/results.jsonl")


if __name__ == "__main__":
    main()
