"""把 6 个「声音类型」统计量接到生产用的 mel 模型上，看能否超过 0.666。

改动：MLP 分支输入从 378 维 → 384 维（+峰值因子/谱平坦度/包络峰度/自相关峰/慢调制/基频强度）。
其它不变：mel 64×300 + CNN(32/64/128, avg⊕max)，30 epoch，官方 5 折。

用法：python dev/exp_mel_type.py
"""
from __future__ import annotations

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
from official_eval import load_esc, official_folds  # noqa: E402
from exp_mel_cnn import HybridMel  # noqa: E402
from exp_verify_second_half import build_features  # noqa: E402
from exp_fullband import load_wav_sr  # noqa: E402
from exp_sound_type_features import type_stats  # noqa: E402

ESC = ROOT.parent / "audio-cnn" / "data" / "ESC-50-master"
SR, EPOCHS = 8000, 30


def main() -> None:
    classes, y, fold_of = load_esc()
    folds = official_folds(fold_of)
    nC = len(classes)
    MEL = np.load(ROOT / "runs" / "mel64_8k.npy")
    PF = np.load(ROOT / "runs" / "feat_perframe.npy")
    ENV = np.load(ROOT / "runs" / "feat_frame_env12.npy")
    Xs = build_features(PF, ENV, 0, 40)

    import csv
    rows = list(csv.DictReader(open(ESC / "meta" / "esc50.csv", encoding="utf-8")))
    by = defaultdict(list)
    for r in rows:
        by[r["category"]].append(ESC / "audio" / r["filename"])
    paths = [p for c in classes for p in by[c]]
    W = [load_wav_sr(p, SR) for p in paths]
    TS = np.array([type_stats(w) for w in W], dtype=np.float32)
    X = np.hstack([Xs, TS]).astype(np.float32)
    print(f"MLP 分支输入 {X.shape[1]} 维（378 + 6）")

    E = torch.tensor(MEL[:, None, :, 0:250])
    accs = []
    t0 = time.time()
    for f, (tr, te) in enumerate(folds):
        mu, sd = E[tr].mean(), E[tr].std() + 1e-6
        A = (E[tr] - mu) / sd
        B = (E[te] - mu) / sd
        sm, ss = X[tr].mean(0), X[tr].std(0) + 1e-6
        Xa = torch.tensor((X[tr] - sm) / ss, dtype=torch.float32)
        Xb = torch.tensor((X[te] - sm) / ss, dtype=torch.float32)
        torch.manual_seed(200 + f)
        m = HybridMel(X.shape[1], nC)
        opt = torch.optim.Adam(m.parameters(), lr=1e-3, weight_decay=1e-4)
        sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=EPOCHS)
        lf = nn.CrossEntropyLoss(label_smoothing=0.05)
        yt = torch.tensor(y[tr])
        for ep in range(EPOCHS):
            perm = torch.randperm(len(A))
            for i in range(0, len(perm), 64):
                ii = perm[i:i + 64]
                loss = lf(m(A[ii], Xa[ii]), yt[ii])
                opt.zero_grad(set_to_none=True)
                loss.backward()
                opt.step()
            sch.step()
        m.eval()
        with torch.no_grad():
            pr = m(B, Xb).argmax(1).numpy()
        accs.append(float(np.mean(pr == y[te])))
        print(f"  fold {f+1}: {accs[-1]:.3f}  ({time.time()-t0:.0f}s)", flush=True)
    print(f"\nmel + 6 类型统计量：{np.mean(accs):.3f} ± {np.std(accs):.3f}  （基线 mel 0.666）")
    (ROOT / "runs" / "mel_type.json").write_text(json.dumps(
        {"mel_plus_type": round(float(np.mean(accs)), 4), "std": round(float(np.std(accs)), 4),
         "baseline": 0.666}, ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
