"""多标签样本「算几个样本」的实验：rain vs thunderstorm。

FSD50K 里有 164 条同时标了 Rain 和 Thunderstorm 的片段（同一段音频既有雷又有雨）。
问题：训练时这段音频应该

  A esc_only      只用 ESC-50（rain 40 / thunder 40）                —— 基线
  B both          这对片段同时算作 rain 和 thunder 的样本             —— 「一条算两个」
  C rain_only     这对片段只算 rain，thunder 不给                     —— 「一条算一个」
  D distinct      这对片段算 rain；thunder 另给同样多的独立雷声片段   —— 数量对齐的对照

评估：ESC-50 的 rain / thunder 各 40 条做测试（分组 5 折），MLP + 时间特征，seed 1。

用法：python dev/exp_multilabel_credit.py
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
from run_eval import load_snn, load_temporal, mlp_eval  # noqa: E402

from scipy.io import wavfile                       # noqa: E402
from scipy.signal import resample_poly             # noqa: E402

ESC = ROOT.parent / "audio-cnn" / "data" / "ESC-50-master"
POOL = ROOT / "data" / "pool"
SR = 8000
PAIR_CLASSES = ["rain", "thunderstorm"]          # 本实验的 2 类


def load_wav(path: Path) -> np.ndarray:
    fs, x = wavfile.read(path)
    x = x.astype(np.float32)
    if x.ndim > 1:
        x = x.mean(1)
    if fs != SR:
        g = np.gcd(SR, fs)
        x = resample_poly(x, SR // g, fs // g)
    return x / (np.abs(x).max() + 1e-9)


def esc_paths(cls: str) -> list[Path]:
    import csv
    rows = list(csv.DictReader(open(ESC / "meta" / "esc50.csv", encoding="utf-8")))
    return [ESC / "audio" / r["filename"] for r in rows if r["category"] == cls]


def pool_files(cls: str) -> list[Path]:
    return sorted((POOL / "fsd50k" / cls).glob("*.wav"))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=1)
    args = ap.parse_args()

    man = [json.loads(l) for l in
           (POOL / "manifest.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    per_file = defaultdict(set)
    for r in man:
        if r["source"] == "fsd50k" and r["class"] in PAIR_CLASSES:
            per_file[Path(r["path"]).name].add(r["class"])
    pair_names = {k for k, v in per_file.items() if v == set(PAIR_CLASSES)}
    print(f"同标 rain+thunder 的片段：{len(pair_names)} 条")

    pair_paths = [POOL / "fsd50k" / "rain" / n for n in sorted(pair_names)]
    thunder_all = pool_files("thunderstorm")
    distinct_thunder = [p for p in thunder_all if p.name not in pair_names][: len(pair_paths)]
    print(f"独立的雷声片段（不在这批里）：{len(distinct_thunder)} 条")

    rain_esc, th_esc = esc_paths("rain"), esc_paths("thunderstorm")
    print(f"ESC 测试集：rain {len(rain_esc)} / thunder {len(th_esc)}")

    # 特征缓存：同一个文件只算一次
    ns = load_snn(ESC)
    Net = ns["Net"]
    temporal = load_temporal(ESC)["temporal_feats"]
    net = Net(seed=args.seed)
    cache: dict[Path, np.ndarray] = {}

    def feats(p: Path) -> np.ndarray:
        if p not in cache:
            w = load_wav(p)
            cache[p] = np.concatenate([net.run(w), temporal(w)])
        return cache[p]

    t0 = time.time()
    X_esc = np.array([feats(p) for p in rain_esc + th_esc])
    y_esc = np.array([0] * len(rain_esc) + [1] * len(th_esc))
    X_pair = np.array([feats(p) for p in pair_paths]) if pair_paths else np.zeros((0, X_esc.shape[1]))
    X_th = np.array([feats(p) for p in distinct_thunder]) if distinct_thunder else np.zeros((0, X_esc.shape[1]))
    print(f"特征就绪 {time.time()-t0:.0f}s")

    # 分组 5 折（ESC 样本切分）
    n_esc = len(X_esc)
    idx = np.random.default_rng(42).permutation(n_esc)
    parts = np.array_split(idx, 5)

    configs = {
        "A_esc_only": (None, None),
        "B_both": (np.vstack([X_pair, X_pair]), np.array([0] * len(X_pair) + [1] * len(X_pair))),
        "C_rain_only": (X_pair, np.array([0] * len(X_pair))),
        "D_distinct": (np.vstack([X_pair, X_th]), np.array([0] * len(X_pair) + [1] * len(X_th))),
    }

    out = {}
    for name, (X_add, y_add) in configs.items():
        accs, per = [], np.zeros(2)
        for f in range(5):
            te = parts[f]
            tr = np.concatenate([parts[j] for j in range(5) if j != f])
            if X_add is not None:
                F = np.vstack([X_esc, X_add])
                Y = np.concatenate([y_esc, y_add])
                tr_idx = np.concatenate([tr, np.arange(len(X_esc), len(F))])
            else:
                F, Y, tr_idx = X_esc, y_esc, tr
            a, pc = mlp_eval(F, Y, [(tr_idx, te)], 2, epochs=200)
            accs.append(a[0])
            per += pc / 5
        out[name] = {"acc": round(float(np.mean(accs)), 4),
                     "rain": round(float(per[0]), 3), "thunder": round(float(per[1]), 3),
                     "n_train_extra": 0 if X_add is None else len(X_add)}
        print(f"{name:12s} 训练额外 {out[name]['n_train_extra']:3d} 条  "
              f"acc {np.mean(accs):.3f}  rain {per[0]:.2f}  thunder {per[1]:.2f}")

    (ROOT / "runs" / "multilabel_credit.json").write_text(
        json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print("\n→ runs/multilabel_credit.json")


if __name__ == "__main__":
    main()
