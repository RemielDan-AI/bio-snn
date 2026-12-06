"""空间放大 L=1.0 vs 1.4：对 50 类下游准确率的影响。

前面测出 L=1.4 的特征更可分（余弦差 +37%），这里验证它能不能变成准确率。
ESC-50 全量 2000 条，50 类，均衡采样 5 折。

用法：python dev/exp_space_train.py
"""
from __future__ import annotations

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
from exp_space_size import NetSpace, load_wav, PER_CLASS  # noqa: E402,F401

ESC = ROOT.parent / "audio-cnn" / "data" / "ESC-50-master"
NF = 40
LS = (1.0, 1.4)


def main() -> None:
    import csv
    rows = list(csv.DictReader(open(ESC / "meta" / "esc50.csv", encoding="utf-8")))
    classes = sorted({r["category"] for r in rows})
    ci = {c: i for i, c in enumerate(classes)}
    by = {}
    for r in rows:
        by.setdefault(r["category"], []).append(ESC / "audio" / r["filename"])
    W, y = [], []
    for c in classes:
        for p in by[c]:
            W.append(load_wav(p))
            y.append(ci[c])
    y = np.array(y)
    Y1 = np.eye(len(classes), dtype=np.float32)[y]
    idx = np.random.default_rng(42).permutation(len(y))
    parts = np.array_split(idx, 5)

    temporal = load_temporal(ESC)["temporal_feats"]

    out = {}
    for L in LS:
        t0 = time.time()
        net = NetSpace(1200, 12, L=L, seed=1)
        F = np.array([np.concatenate([net.run(w), temporal(w, n_frames=NF)]) for w in W],
                     dtype=np.float32)
        accs = []
        for f in range(5):
            np.random.seed(1000 + f)
            torch.manual_seed(1000 + f)
            tr, te = np.concatenate([parts[j] for j in range(5) if j != f]), parts[f]
            mu, sd = F[tr].mean(0), F[tr].std(0) + 1e-6
            A = torch.tensor((F[tr] - mu) / sd, dtype=torch.float32)
            yt = torch.tensor(Y1[tr])
            lab = Y1[tr].argmax(1)
            cnt = np.bincount(lab, minlength=len(classes)).astype(np.float64)
            w = 1.0 / np.maximum(cnt[lab], 1)
            w = w / w.sum()
            m = nn.Linear(F.shape[1], len(classes))
            opt = torch.optim.Adam(m.parameters(), lr=5e-4, weight_decay=1e-3)
            lossf = nn.BCEWithLogitsLoss()
            for ep in range(60):
                perm = torch.from_numpy(np.random.choice(len(A), size=len(A), replace=True, p=w))
                for i in range(0, len(perm), 256):
                    ii = perm[i:i + 256]
                    loss = lossf(m(A[ii]), yt[ii])
                    opt.zero_grad(set_to_none=True)
                    loss.backward()
                    opt.step()
            m.eval()
            with torch.no_grad():
                pr = m(torch.tensor((F[te] - mu) / sd, dtype=torch.float32)).argmax(1).numpy()
            accs.append(float(np.mean(pr == y[te])))
        out[L] = {"acc": round(float(np.mean(accs)), 4), "std": round(float(np.std(accs)), 4),
                  "indeg": round(net.indeg_syn, 2), "field_norm": round(net.field_norm, 3),
                  "secs": round(time.time() - t0, 0)}
        print(f"L={L}  50 类 CV {np.mean(accs):.3f} ± {np.std(accs):.3f}  "
              f"(入度 {net.indeg_syn:.2f}, 场源 {net.indeg_fld:.1f}) ({time.time()-t0:.0f}s)")

    (ROOT / "runs" / "space_train.json").write_text(
        json.dumps({str(k): v for k, v in out.items()}, ensure_ascii=False, indent=2),
        encoding="utf-8")
    print("\n→ runs/space_train.json")


if __name__ == "__main__":
    main()
