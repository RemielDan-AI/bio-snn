"""CNN 与 SNN 在同一划分（ESC-50 官方 5 折）上的对比。

CNN 侧：复用 audio-cnn 项目的 log-mel 缓存（64 mel × 22.05 kHz × 500 帧）
        与 AudioCNN（400k 参数），每折训练 N 个 epoch。
SNN 侧：现行默认（8 频带、330 神经元、STDP、MLP 读出）= 0.4995。

用法：python dev/compare_cnn_official.py --epochs 15
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
AUDIO = ROOT.parent / "audio-cnn"
sys.path.insert(0, str(AUDIO / "src"))
sys.path.insert(0, str(ROOT / "dev"))

import torch                                                    # noqa: E402
import torch.nn as nn                                           # noqa: E402
from audionet.cache import MelCache                             # noqa: E402
from audionet.model import AudioCNN                             # noqa: E402
from official_eval import load_esc, official_folds              # noqa: E402

ESC = ROOT.parent / "audio-cnn" / "data" / "ESC-50-master"
CACHE = AUDIO / "data" / "cache" / "esc50_mel64_sr22050_h220"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=15)
    ap.add_argument("--device", default="cpu")
    args = ap.parse_args()

    classes, y, fold_of = load_esc(ESC / "meta" / "esc50.csv")
    folds = official_folds(fold_of)
    nC = len(classes)
    rows = list(csv.DictReader(open(ESC / "meta" / "esc50.csv", encoding="utf-8")))
    by = {}
    for r in rows:
        by.setdefault(r["category"], []).append(r)
    fnames = [r["filename"] for c in classes for r in by[c]]

    cache = MelCache(CACHE.with_suffix(".npy"), CACHE.with_suffix(".json"))
    X = np.stack([cache.arr[cache.rows[fn]] for fn in fnames]).astype(np.float32)
    print(f"mel 缓存 {X.shape}  设备 {args.device}")
    Xt = torch.tensor(X).unsqueeze(1)          # (2000, 1, 64, T)
    mean, std = Xt.mean(), Xt.std()
    Xt = (Xt - mean) / (std + 1e-6)
    yt = torch.tensor(y)

    dev = torch.device(args.device)
    accs, times = [], []
    for f, (tr, te) in enumerate(folds):
        t0 = time.time()
        torch.manual_seed(1000 + f)
        model = AudioCNN(n_mels=X.shape[1], n_classes=nC).to(dev)
        opt = torch.optim.Adam(model.parameters(), lr=1e-3, weight_decay=1e-4)
        sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs)
        lf = nn.CrossEntropyLoss(label_smoothing=0.05)
        for ep in range(args.epochs):
            model.train()
            perm = torch.randperm(len(tr))
            for i in range(0, len(perm), 64):
                ii = torch.tensor(tr[perm[i:i + 64]])
                xb, yb = Xt[ii].to(dev), yt[ii].to(dev)
                loss = lf(model(xb), yb)
                opt.zero_grad(set_to_none=True)
                loss.backward()
                opt.step()
            sch.step()
        model.eval()
        with torch.no_grad():
            pr = model(Xt[te].to(dev)).argmax(1).cpu().numpy()
        accs.append(float(np.mean(pr == y[te])))
        times.append(time.time() - t0)
        print(f"fold {f+1}: {accs[-1]:.3f}  ({times[-1]:.0f}s)")

    n_params = sum(p.numel() for p in model.parameters())
    out = {"cnn_acc": round(float(np.mean(accs)), 4), "cnn_std": round(float(np.std(accs)), 4),
           "cnn_params": int(n_params), "epochs": args.epochs,
           "secs_per_fold": round(float(np.mean(times)), 1),
           "snn_acc": 0.4995, "snn_params": int(330 * 50 * 0 + 378 * 512 + 512 * 50)}
    print(json.dumps(out, ensure_ascii=False, indent=2))
    (ROOT / "runs" / "cnn_vs_snn_official.json").write_text(
        json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print("→ runs/cnn_vs_snn_official.json")


if __name__ == "__main__":
    main()
