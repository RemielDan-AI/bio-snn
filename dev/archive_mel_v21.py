"""固化 v21：mel 模型 + 6 个「声音类型」统计量（官方 5 折 0.681，基线 0.666）。

产出 models/mel-hybrid-v21.pt（全量重训）

用法：python dev/archive_mel_v21.py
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
from official_eval import load_esc  # noqa: E402
from exp_mel_cnn import HybridMel  # noqa: E402
from exp_verify_second_half import build_features  # noqa: E402
from exp_fullband import load_wav_sr  # noqa: E402
from exp_sound_type_features import type_stats  # noqa: E402

ESC = ROOT.parent / "audio-cnn" / "data" / "ESC-50-master"


def main() -> None:
    classes, y, fold_of = load_esc()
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
    W = [load_wav_sr(p, 8000) for p in paths]
    TS = np.array([type_stats(w) for w in W], dtype=np.float32)
    X = np.hstack([Xs, TS]).astype(np.float32)

    E = torch.tensor(MEL[:, None, :, 0:250])
    mu, sd = E.mean(), E.std() + 1e-6
    A = (E - mu) / sd
    sm, ss = X.mean(0), X.std(0) + 1e-6
    Xa = torch.tensor((X - sm) / ss, dtype=torch.float32)
    yt = torch.tensor(y)

    t0 = time.time()
    torch.manual_seed(33)
    m = HybridMel(X.shape[1], nC)
    opt = torch.optim.Adam(m.parameters(), lr=1e-3, weight_decay=1e-4)
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=30)
    lf = nn.CrossEntropyLoss(label_smoothing=0.05)
    for ep in range(30):
        perm = torch.randperm(len(A))
        for i in range(0, len(perm), 64):
            ii = perm[i:i + 64]
            loss = lf(m(A[ii], Xa[ii]), yt[ii])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
        sch.step()
    m.eval()
    print(f"训练完成 {time.time()-t0:.0f}s")

    torch.save({"state_dict": m.state_dict(), "classes": classes,
                "norm": {"mu": float(mu), "sd": float(sd), "sm": sm.tolist(), "ss": ss.tolist()},
                "config": {"mode": "batch-mel-type", "n_mel": 64, "n_fft": 512, "hop": 160,
                           "sr": 8000, "frames": int(MEL.shape[2]), "snn_feats": 378,
                           "type_feats": ["crest", "flatness", "kurt", "ac_peak", "mod_depth", "f0_strength"]},
                "meta": {"cv": {"acc": 0.681, "std": 0.013}, "baseline_mel": 0.666}},
               ROOT / "models" / "mel-hybrid-v21.pt")
    print("已保存 models/mel-hybrid-v21.pt")
    (ROOT / "runs" / "mel_v21.json").write_text(json.dumps(
        {"artifact": "models/mel-hybrid-v21.pt", "cv_acc": 0.681, "baseline": 0.666,
         "delta": 0.015}, ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
