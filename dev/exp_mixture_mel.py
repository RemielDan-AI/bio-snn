"""混合任务的 mel 版：64×300 mel 谱 + 多标签 BCE，测两源全对率。

配对与 v18 混合实验完全一致（rng(5)、折内配对、训练折内配对/测试折内配对）。

流程：
  1. 为 4922 个混合片段算 mel（约 5 分钟）
  2. 5 折训练（每折：干净 1600 + 训练对，测试对评估）
  3. 输出 rel 0.5~0.8 的全对 / 至少一个 / F1 / 平均报数

用法：python dev/exp_mixture_mel.py [--epochs 18]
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
from exp_fullband import load_wav_sr  # noqa: E402
from exp_mel_cnn import MelCNN, mel_filterbank, mel_spec  # noqa: E402
from exp_mixture_hybrid import metrics  # noqa: E402

ESC = ROOT.parent / "audio-cnn" / "data" / "ESC-50-master"
SR, T = 8000, 300
POS_W = 20.0


def mix_two(a, b):
    n = min(len(a), len(b))
    return a[:n] / (np.sqrt((a[:n] ** 2).mean()) + 1e-9) + \
        b[:n] / (np.sqrt((b[:n] ** 2).mean()) + 1e-9)


def main() -> None:
    epochs = 18
    if "--epochs" in sys.argv:
        epochs = int(sys.argv[sys.argv.index("--epochs") + 1])

    classes, y, fold_of = load_esc()
    folds = official_folds(fold_of)
    nC = len(classes)
    import csv
    rows = list(csv.DictReader(open(ESC / "meta" / "esc50.csv", encoding="utf-8")))
    by = {}
    for r in rows:
        by.setdefault(r["category"], []).append(ESC / "audio" / r["filename"])
    paths = [p for c in classes for p in by[c]]
    W = [load_wav_sr(p, SR) for p in paths]
    MEL_CLEAN = np.load(ROOT / "runs" / "mel64_8k.npy")

    cache = ROOT / "runs" / "mel_mix.npz"
    if cache.exists():
        d = np.load(cache)
        MEL_M, YM, fold_of_pair, grp = d["mel"], d["Y"], d["fold"], d["grp"]
        print(f"复用混合 mel {MEL_M.shape}")
    else:
        fb = mel_filterbank()
        rng = np.random.default_rng(5)
        mel_list, y_list, f_list, g_list = [], [], [], []
        t0 = time.time()
        for f, (tr, te) in enumerate(folds):
            for gi, group in enumerate((tr, te)):
                perm = rng.permutation(len(group))
                for a in range(0, len(perm) - 1, 2):
                    i, j = group[perm[a]], group[perm[a + 1]]
                    if y[i] == y[j]:
                        continue
                    x = mix_two(W[i], W[j])
                    mm = mel_spec(x, fb)
                    out = np.zeros((64, T), dtype=np.float32)
                    k = min(T, mm.shape[1])
                    out[:, :k] = mm[:, :k]
                    mel_list.append(out)
                    lab = np.zeros(nC, dtype=np.float32)
                    lab[[y[i], y[j]]] = 1
                    y_list.append(lab)
                    f_list.append(f + 1)
                    g_list.append(gi)          # 0 = 训练组, 1 = 测试组
            print(f"  fold {f+1} 配对完成 ({time.time()-t0:.0f}s)", flush=True)
        MEL_M = np.array(mel_list, dtype=np.float32)
        YM = np.array(y_list, dtype=np.float32)
        fold_of_pair = np.array(f_list)
        grp = np.array(g_list)
        np.savez_compressed(cache, mel=MEL_M, Y=YM, fold=fold_of_pair, grp=grp)

    preds_all, srcs = [], []
    t0 = time.time()
    for f, (tr, te) in enumerate(folds):
        use_tr = np.where((fold_of_pair == f + 1) & (grp == 0))[0]
        use_te = np.where((fold_of_pair == f + 1) & (grp == 1))[0]
        Ef = np.concatenate([MEL_CLEAN[tr], MEL_M[use_tr]], 0)[:, None, :, :]
        Yf = np.vstack([np.eye(nC, dtype=np.float32)[y[tr]], YM[use_tr]])
        X = torch.tensor(Ef)
        mu, sd = X.mean(), X.std() + 1e-6
        A = ((X - mu) / sd)
        B = ((torch.tensor(MEL_M[use_te][:, None, :, :]) - mu) / sd)
        Ytt = torch.tensor(Yf)
        torch.manual_seed(3000 + f)
        m = MelCNN(nC)
        opt = torch.optim.Adam(m.parameters(), lr=1e-3, weight_decay=1e-4)
        sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
        pw = torch.tensor([POS_W] * nC)
        for ep in range(epochs):
            perm = torch.randperm(len(A))
            for i in range(0, len(perm), 64):
                ii = perm[i:i + 64]
                loss = nn.functional.binary_cross_entropy_with_logits(m(A[ii]), Ytt[ii], pos_weight=pw)
                opt.zero_grad(set_to_none=True)
                loss.backward()
                opt.step()
            sch.step()
        m.eval()
        with torch.no_grad():
            preds_all.append(torch.sigmoid(m(B)).numpy())
        srcs.extend([set(np.where(YM[k] > 0)[0].tolist()) for k in use_te])
        print(f"  fold {f+1} 完成 ({time.time()-t0:.0f}s)", flush=True)

    preds = np.vstack(preds_all)
    mx = preds.max(1, keepdims=True)
    out = {"epochs": epochs, "npairs": len(srcs)}
    for rel in (0.5, 0.6, 0.7, 0.8):
        ps = [set(np.where(preds[i] >= rel * mx[i, 0])[0].tolist()) for i in range(len(preds))]
        b, a, f1, sz = metrics(srcs, ps)
        out[f"rel{rel}"] = {"both": round(b, 3), "any": round(a, 3),
                            "f1": round(f1, 3), "set": round(sz, 2)}
        print(f"rel={rel:.1f}  全对 {b:.3f}  至少一个 {a:.3f}  F1 {f1:.3f}  平均报 {sz:.2f}")
    print(f"总耗时 {(time.time()-t0)/60:.1f} 分钟")
    (ROOT / "runs" / "mixture_mel.json").write_text(
        json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print("→ runs/mixture_mel.json")


if __name__ == "__main__":
    main()
