"""流式 mel 版：A'(前 2.5s) / C'(后 2.5s) / B'(全 5s)，CNN 分支用 mel 谱。

窗口（mel 帧，20 ms/帧）：
  A' 0–125（2.5 s）   C' 125–250（后 2.5 s）   B' 0–250（5 s）
SNN 分支仍用 8 带特征（对应窗口的计数 + 时间统计）。

流程：先跑官方 5 折 CV → 打印验证曲线 → 若整体 >= 0.62 则在全量上重训并保存
      models/stream-hybrid-v19.pt

用法：python dev/exp_stream_mel.py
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
from official_eval import load_esc, official_folds  # noqa: E402
from exp_mel_cnn import HybridMel  # noqa: E402
from exp_verify_second_half import build_features  # noqa: E402

WIN = {"A": (0, 125), "C": (125, 250), "B": (0, 250)}


def train_win(MEL, Xs, y, folds, nC, a, b, epochs=30, seed=0):
    E = torch.tensor(MEL[:, None, :, a:b])
    accs, probs = [], np.zeros((len(y), nC), dtype=np.float32)
    for f, (tr, te) in enumerate(folds):
        mu, sd = E[tr].mean(), E[tr].std() + 1e-6
        A = (E[tr] - mu) / sd
        B = (E[te] - mu) / sd
        sm, ss = Xs[tr].mean(0), Xs[tr].std(0) + 1e-6
        Xa = torch.tensor((Xs[tr] - sm) / ss, dtype=torch.float32)
        Xb = torch.tensor((Xs[te] - sm) / ss, dtype=torch.float32)
        torch.manual_seed(seed + f)
        m = HybridMel(Xs.shape[1], nC)
        opt = torch.optim.Adam(m.parameters(), lr=1e-3, weight_decay=1e-4)
        sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
        lf = nn.CrossEntropyLoss(label_smoothing=0.05)
        yt = torch.tensor(y[tr])
        for ep in range(epochs):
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
            p = torch.softmax(m(B, Xb), 1).numpy()
        probs[te] = p
        accs.append(float(np.mean(p.argmax(1) == y[te])))
        print(f"    fold {f+1}: {accs[-1]:.3f}", flush=True)
    return float(np.mean(accs)), float(np.std(accs)), probs


def main() -> None:
    classes, y, fold_of = load_esc()
    folds = official_folds(fold_of)
    nC = len(classes)
    MEL = np.load(ROOT / "runs" / "mel64_8k.npy")
    PF = np.load(ROOT / "runs" / "feat_perframe.npy")
    ENV = np.load(ROOT / "runs" / "feat_frame_env12.npy")

    out = {}
    probs = {}
    t_all = time.time()
    for k, (a, b) in WIN.items():
        Xs = build_features(PF, ENV, 0 if k != "C" else 20, 40 if k != "C" else 40)
        if k == "C":
            Xs = build_features(PF, ENV, 20, 40)
        elif k == "A":
            Xs = build_features(PF, ENV, 0, 20)
        else:
            Xs = build_features(PF, ENV, 0, 40)
        print(f"[{k}'] 窗口 mel {a}–{b}", flush=True)
        t0 = time.time()
        acc, std, p = train_win(MEL, Xs, y, folds, nC, a, b, seed={"A": 0, "C": 100, "B": 200}[k])
        probs[k] = p
        out[k] = {"acc": round(acc, 4), "std": round(std, 4), "sec": round(time.time() - t0, 0)}
        print(f"[{k}'] {acc:.3f} ± {std:.3f}  ({time.time()-t0:.0f}s)", flush=True)

    kA = probs["A"].argmax(1)
    kB = probs["B"].argmax(1)
    sup = probs["B"][np.arange(len(y)), kA]
    curve = []
    for tau in (0.3, 0.4, 0.5, 0.6):
        ok = sup >= tau
        if ok.sum() == 0:
            continue
        curve.append({"tau": tau, "coverage": round(float(ok.mean()), 3),
                      "acc_confirmed": round(float(np.mean(kA[ok] == y[ok])), 3),
                      "acc_policyB": round(float(np.mean(np.where(ok, kA, kB) == y)), 3)})
    out["curve"] = curve
    print("\n验证曲线：")
    for r in curve:
        print(f"  tau={r['tau']:.2f} 覆盖 {r['coverage']:.3f} 确认后 {r['acc_confirmed']:.3f} "
              f"整体 {r['acc_policyB']:.3f}")
    print(f"总耗时 {(time.time()-t_all)/60:.1f} 分钟")

    (ROOT / "runs" / "stream_mel.json").write_text(
        json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print("→ runs/stream_mel.json")


if __name__ == "__main__":
    main()
