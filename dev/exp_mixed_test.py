"""在「混合测试集」上对比 A/B/C/D：ESC 留出折 + FSD 留出片段。

之前所有评估都只看 ESC 域，对「加了 FSD 的模型」不公平——它们可能只是迁移到了 FSD 域。
这里准备一个混合测试集：

  ESC 部分：分组 5 折里每折的测试折（共 400 条，单标签）
  FSD 部分：每类再抽 20 条**没有参与任何训练**的片段（共 200 条，多标签）

分别报告 ESC 准确率、FSD 命中率（预测命中该片段任一标签即算对）、以及混合总体。

用法：python dev/exp_mixed_test.py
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
    ap.add_argument("--fsd-train", type=int, default=64, dest="fsd_train")
    ap.add_argument("--fsd-test", type=int, default=20, dest="fsd_test")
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
    fsd_train, fsd_test = [], []
    for c in CLASSES:
        cand = sorted([k for k, v in by_file.items() if c in v["labels"]])
        rng.shuffle(cand)
        n_tr = min(args.fsd_train, max(0, len(cand) - args.fsd_test))
        take_tr = cand[:n_tr]
        take_te = cand[n_tr:n_tr + args.fsd_test]
        fsd_train += [(POOL / by_file[k]["path"], by_file[k]["labels"]) for k in take_tr]
        fsd_test += [(POOL / by_file[k]["path"], by_file[k]["labels"], c) for k in take_te]
        print(f"  {c}: 训练 {len(take_tr)} / 测试 {len(take_te)}")
    print(f"FSD 训练 {len(fsd_train)} / 测试 {len(fsd_test)}")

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
    X_esc = np.array([feat(p) for c in CLASSES for p in esc[c]])
    y_esc = np.array([i for i, c in enumerate(CLASSES) for _ in esc[c]])
    X_ftr = np.array([feat(p) for p, _ in fsd_train])
    Y_ftr = np.zeros((len(fsd_train), len(CLASSES)), dtype=np.float32)
    for i, (_, labs) in enumerate(fsd_train):
        for c in labs:
            if c in CLASSES:
                Y_ftr[i, CLASSES.index(c)] = 1.0
    X_fte = np.array([feat(p) for p, _, _ in fsd_test])
    y_fte = np.array([CLASSES.index(c) for _, _, c in fsd_test])
    print(f"特征就绪 {time.time()-t0:.0f}s")

    n_e = len(X_esc)
    idx = np.random.default_rng(42).permutation(n_e)
    parts = np.array_split(idx, 5)

    def run(name, esc_per_class):
        F = np.vstack([X_esc, X_ftr])
        Y = np.zeros((len(F), len(CLASSES)), dtype=np.float32)
        Y[:n_e] = np.eye(len(CLASSES), dtype=np.float32)[y_esc]
        Y[n_e:] = Y_ftr
        esc_hits, fsd_hits, n_esc, n_fsd = 0, 0, 0, 0
        for f in range(5):
            te = parts[f]
            tr = np.concatenate([parts[j] for j in range(5) if j != f])
            tr_esc = tr[(tr % 40) < esc_per_class] if esc_per_class < 40 else tr
            tr_idx = np.concatenate([tr_esc, np.arange(n_e, len(F))])
            # 训练一次，两个测试段落都打分
            import torch
            import torch.nn as nn

            torch.manual_seed(1000 + f)
            A_, b_ = F[tr_idx], Y[tr_idx]
            mu, sd = A_.mean(0), A_.std(0) + 1e-6
            At = torch.tensor((A_ - mu) / sd, dtype=torch.float32)
            yt = torch.tensor(b_, dtype=torch.float32)
            net2 = nn.Sequential(nn.Linear(At.shape[1], 128), nn.ReLU(), nn.Dropout(0.2),
                                 nn.Linear(128, len(CLASSES)))
            opt = torch.optim.Adam(net2.parameters(), lr=1e-3, weight_decay=1e-4)
            lossf = nn.BCEWithLogitsLoss()
            for _ in range(200):
                perm = torch.randperm(len(At))
                for i in range(0, len(perm), 64):
                    ii = perm[i:i + 64]
                    loss = lossf(net2(At[ii]), yt[ii])
                    opt.zero_grad(set_to_none=True)
                    loss.backward()
                    opt.step()
            net2.eval()
            with torch.no_grad():
                pe = torch.sigmoid(net2(torch.tensor((X_esc[te] - mu) / sd,
                                                     dtype=torch.float32))).argmax(1).numpy()
                pf = torch.sigmoid(net2(torch.tensor((X_fte - mu) / sd,
                                                     dtype=torch.float32))).argmax(1).numpy()
            esc_hits += int((pe == y_esc[te]).sum())
            n_esc += len(te)
            # FSD：命中该片段任一标签就算对
            labs_f = [set(by_file[Path(p).name]["labels"]) for p in [x[0] for x in fsd_test]]
            for pred, labs in zip(pf, labs_f):
                fsd_hits += int(CLASSES[pred] in labs)
            n_fsd += len(pf)
        from collections import Counter as _C
        print('   FSd 预测分布', dict(_C(CLASSES[i] for i in pf).most_common(5)),
              ' 真值标签分布', dict(_C(CLASSES[i] for i in y_fte).most_common(5)))
        e_acc, f_acc = esc_hits / n_esc, fsd_hits / n_fsd
        mixed = (esc_hits + fsd_hits) / (n_esc + n_fsd)
        print(f"{name:16s} ESC {e_acc:.3f}  FSD(任一标签) {f_acc:.3f}  混合 {mixed:.3f}")
        return {"esc": round(e_acc, 4), "fsd": round(f_acc, 4), "mixed": round(mixed, 4)}

    out = {}
    out["A_esc40"] = run("A esc40", 40)
    out["B_fsd64"] = run("B fsd64", 0)
    out["C_fsd64_esc20"] = run("C fsd64+esc20", 20)
    out["D_fsd64_esc40"] = run("D fsd64+esc40", 40)

    (ROOT / "runs" / "mixed_test.json").write_text(
        json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print("\n→ runs/mixed_test.json")


if __name__ == "__main__":
    main()
