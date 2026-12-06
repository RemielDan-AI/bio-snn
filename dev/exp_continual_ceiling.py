"""持续性学习的可行性前置测量：冻结 mel-CNN 主干后，线性/原型读出能到多少？

这决定了「不遗忘」路线的天花板：
  原型/NCM 读出可以零遗忘地增量加类，但它有线性上限。
  如果冻结特征上的线性精度只有 0.45，那这条路只能当「低成本小增量」；
  如果接近 0.65，那它可以直接做主力。

做法：
  1. 用 mel-hybrid-v21.pt 的 CNN 主干 + MLP 主干分别抽 256 维
  2. 在冻结特征上比：线性 one-vs-rest、最近类均值（NCM）、余弦原型
  3. 同时跑「从头训练的 MLP」作为上限对照（0.681 已知）

用法：python dev/exp_continual_ceiling.py
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "dev"))
from official_eval import load_esc, official_folds  # noqa: E402
from exp_mel_cnn import HybridMel  # noqa: E402
from exp_verify_second_half import build_features  # noqa: E402
from exp_sound_type_features import type_stats  # noqa: E402
from exp_fullband import load_wav_sr  # noqa: E402

ESC = ROOT.parent / "audio-cnn" / "data" / "ESC-50-master"


def main() -> None:
    classes, y, fold_of = load_esc()
    folds = official_folds(fold_of)
    nC = len(classes)

    ckpt = torch.load(ROOT / "models" / "mel-hybrid-v21.pt", map_location="cpu", weights_only=False)
    mel = np.load(ROOT / "runs" / "mel64_8k.npy")[:, None, :, 0:250]
    PF = np.load(ROOT / "runs" / "feat_perframe.npy")
    ENV = np.load(ROOT / "runs" / "feat_frame_env12.npy")
    Xs = build_features(PF, ENV, 0, 40)
    import csv
    rows = list(csv.DictReader(open(ESC / "meta" / "esc50.csv", encoding="utf-8")))
    by = {}
    for r in rows:
        by.setdefault(r["category"], []).append(ESC / "audio" / r["filename"])
    paths = [p for c in classes for p in by[c]]
    TS = np.array([type_stats(load_wav_sr(p, 8000)) for p in paths], dtype=np.float32)
    X = np.hstack([Xs, TS]).astype(np.float32)

    norm = ckpt["norm"]
    E = torch.tensor((mel - norm["mu"]) / (norm["sd"] + 1e-6), dtype=torch.float32)
    sm = np.array(norm["sm"], dtype=np.float32)
    ss = np.array(norm["ss"], dtype=np.float32)
    Xt = torch.tensor((X - sm) / (ss + 1e-6), dtype=torch.float32)

    m = HybridMel(X.shape[1], nC)
    m.load_state_dict(ckpt["state_dict"])
    m.eval()

    t0 = time.time()
    feats = []
    with torch.no_grad():
        for i in range(0, len(E), 64):
            z = m.cnn.f(E[i:i + 64])
            c = torch.cat([m.cnn.avg(z).flatten(1), m.cnn.mx(z).flatten(1)], 1)
            h = m.mlp(Xt[i:i + 64])
            feats.append(torch.cat([c, h], 1).numpy())
    F = np.vstack(feats)
    print(f"冻结特征 {F.shape}  提取耗时 {time.time()-t0:.0f}s")

    def eval_fn(fn):
        accs = []
        for tr, te in folds:
            mu, sd = F[tr].mean(0), F[tr].std(0) + 1e-6
            A, B = (F[tr] - mu) / sd, (F[te] - mu) / sd
            accs.append(float(np.mean(fn(A, y[tr], B) == y[te])))
        return float(np.mean(accs)), float(np.std(accs))

    def linear(A, yt, B, lam=10.0):
        Y = np.eye(nC)[yt]
        W = np.linalg.solve(A.T @ A + lam * np.eye(A.shape[1]), A.T @ Y)
        return (B @ W).argmax(1)

    def ncm(A, yt, B):
        C = np.array([A[yt == c].mean(0) for c in range(nC)])
        D = ((B[:, None, :] - C[None]) ** 2).sum(-1)
        return D.argmin(1)

    def cosine(A, yt, B):
        C = np.array([A[yt == c].mean(0) for c in range(nC)])
        Cn = C / (np.linalg.norm(C, axis=1, keepdims=True) + 1e-9)
        Bn = B / (np.linalg.norm(B, axis=1, keepdims=True) + 1e-9)
        return (Bn @ Cn.T).argmax(1)

    out = {}
    for name, fn in (("线性 one-vs-rest", linear), ("NCM 最近类均值", ncm), ("余弦原型", cosine)):
        a, s = eval_fn(fn)
        out[name] = {"acc": round(a, 4), "std": round(s, 4)}
        print(f"{name:18s} {a:.3f} ± {s:.3f}")

    # 用 logits 的零样本式：直接取全连接输出（相当于冻结整个模型）
    with torch.no_grad():
        p = []
        for i in range(0, len(E), 64):
            p.append(torch.softmax(m(E[i:i + 64], Xt[i:i + 64]), 1).numpy())
    pall = np.vstack(p)
    accs = [float(np.mean(pall[te].argmax(1) == y[te])) for _, te in folds]
    out["冻结整模型"] = {"acc": round(float(np.mean(accs)), 4), "std": round(float(np.std(accs)), 4)}
    print(f"{'冻结整模型':18s} {np.mean(accs):.3f} ± {np.std(accs):.3f}")

    (ROOT / "runs" / "continual_ceiling.json").write_text(
        json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print("\n→ runs/continual_ceiling.json")


if __name__ == "__main__":
    main()
