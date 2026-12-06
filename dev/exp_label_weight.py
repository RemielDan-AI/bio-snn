"""按标签顺序给权重的多标签读出层：主标签 1.0，次标签 w。

为什么不是「算两个样本」：上一个实验显示，把「雨+雷」片段同时算给两类，
thunder 涨到 1.00 但 rain 掉到 0.77——因为次要标签只占片段能量的一小部分。
用软标签（BCE + 权重）能让同一条片段**同时**为两类做贡献，但贡献强度不同。

用法：python dev/exp_label_weight.py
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
CLASSES = ["rain", "thunderstorm"]


def load_wav(p: Path) -> np.ndarray:
    fs, x = wavfile.read(p)
    x = x.astype(np.float32)
    if x.ndim > 1:
        x = x.mean(1)
    if fs != SR:
        g = np.gcd(SR, fs)
        x = resample_poly(x, SR // g, fs // g)
    return x / (np.abs(x).max() + 1e-9)


def bce_eval(X, Ysoft, splits, n_classes, hidden=128, epochs=200, lr=1e-3):
    """Ysoft: (N, C) 软标签；预测取 sigmoid 的 argmax。"""
    accs, per = [], np.zeros(n_classes)
    for fi, (tr, te) in enumerate(splits):
        torch.manual_seed(1000 + fi)
        A, b = X[tr], Ysoft[tr]
        mu, sd = A.mean(0), A.std(0) + 1e-6
        At = torch.tensor((A - mu) / sd, dtype=torch.float32)
        Bt = torch.tensor((X[te] - mu) / sd, dtype=torch.float32)
        yt = torch.tensor(b, dtype=torch.float32)
        net = nn.Sequential(nn.Linear(At.shape[1], hidden), nn.ReLU(), nn.Dropout(0.2),
                            nn.Linear(hidden, n_classes))
        opt = torch.optim.Adam(net.parameters(), lr=lr, weight_decay=1e-4)
        lossf = nn.BCEWithLogitsLoss()
        for _ in range(epochs):
            perm = torch.randperm(len(At))
            for i in range(0, len(perm), 64):
                idx = perm[i:i + 64]
                loss = lossf(net(At[idx]), yt[idx])
                opt.zero_grad(set_to_none=True)
                loss.backward()
                opt.step()
        net.eval()
        with torch.no_grad():
            pred = torch.sigmoid(net(Bt)).argmax(1).numpy()
        truth = Ysoft[te].argmax(1)
        accs.append(float(np.mean(pred == truth)))
        for c in range(n_classes):
            m = truth == c
            if m.sum():
                per[c] += float(np.mean(pred[m] == c)) / len(splits)
    return accs, per


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=1)
    args = ap.parse_args()

    import csv
    rows = list(csv.DictReader(open(ESC / "meta" / "esc50.csv", encoding="utf-8")))
    esc = {c: [ESC / "audio" / r["filename"] for r in rows if r["category"] == c] for c in CLASSES}
    man = [json.loads(l) for l in
           (POOL / "manifest.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    pairs = {}
    for r in man:
        if r["source"] == "fsd50k" and {"Rain", "Thunder"} <= set(r["orig_labels"]):
            pairs[Path(r["path"]).name] = r
    pair_paths = [POOL / "fsd50k" / "rain" / n for n in sorted(pairs)]

    ns = load_snn(ESC)
    net = ns["Net"](seed=args.seed)
    temporal = load_temporal(ESC)["temporal_feats"]
    cache = {}

    def feat(p):
        if p not in cache:
            w = load_wav(p)
            cache[p] = np.concatenate([net.run(w), temporal(w)])
        return cache[p]

    t0 = time.time()
    X_esc = np.array([feat(p) for p in esc["rain"] + esc["thunderstorm"]])
    y_esc = np.array([0] * len(esc["rain"]) + [1] * len(esc["thunderstorm"]))
    X_pair = np.array([feat(p) for p in pair_paths])
    print(f"ESC {len(X_esc)} / 配对 {len(X_pair)}  特征 {time.time()-t0:.0f}s")

    idx = np.random.default_rng(42).permutation(len(X_esc))
    parts = np.array_split(idx, 5)

    def run(name, y_add):
        splits = []
        for f in range(5):
            te = parts[f]
            tr = np.concatenate([parts[j] for j in range(5) if j != f])
            splits.append((np.concatenate([tr, np.arange(len(X_esc), len(X_esc) + len(X_pair))]), te))
        X = np.vstack([X_esc, X_pair])
        Y = np.zeros((len(X), 2), dtype=np.float32)
        Y[np.arange(len(X_esc)), y_esc] = 1.0
        Y[len(X_esc):] = y_add
        accs, per = bce_eval(X, Y, splits, 2, epochs=200)
        print(f"{name:22s} acc {np.mean(accs):.3f}  rain {per[0]:.2f}  thunder {per[1]:.2f}")
        return {"acc": round(float(np.mean(accs)), 4),
                "rain": round(float(per[0]), 3), "thunder": round(float(per[1]), 3)}

    out = {}
    out["E_w0.3"] = run("主雷1.0/次雨0.3", np.array([[0.3, 1.0]] * len(X_pair)))
    out["F_w0.5"] = run("主雷1.0/次雨0.5", np.array([[0.5, 1.0]] * len(X_pair)))
    out["G_both1"] = run("两类都给1.0", np.array([[1.0, 1.0]] * len(X_pair)))
    out["H_rain1"] = run("只给雨1.0", np.array([[1.0, 0.0]] * len(X_pair)))

    (ROOT / "runs" / "label_weight.json").write_text(
        json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print("\n→ runs/label_weight.json")


if __name__ == "__main__":
    main()
