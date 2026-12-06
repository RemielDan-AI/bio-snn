"""这 6 段真实录音彼此能不能分开？——决定「风声」该怎么定义。

做法：
  每段取若干 5 秒块 → 512 维嵌入
  20 块训练 / 剩下的测试，训一个头部，看混淆矩阵
  （主干冻结，只训头部；只测这 6 类，不与 ESC 混）

用途：
  如果能分开 → 应该定义成多个类（树叶沙沙 / 麦田沙沙 / 芦苇水边 …）
  如果分不开 → 合并成一个「草木沙沙」类，避免「wind」变成垃圾桶

用法：python dev/exp_wind_taxonomy.py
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
from learn_new_audio import load_wav8k, chunks  # noqa: E402
from new_audio_predict import ModelV21  # noqa: E402

SOURCES = {"沸腾": "boiling_8k.wav", "麦田1": "wheat_8k.wav", "麦田2": "wheat2_8k.wav",
           "树叶": "leaves_8k.wav", "竹林": "bamboo_8k.wav", "芦苇水": "reeds_8k.wav"}
N_TRAIN = 20
N_TEST = 40


def main() -> None:
    mv = ModelV21()
    cache = ROOT / "runs" / "wind_tax_emb.npz"
    if cache.exists():
        d = np.load(cache, allow_pickle=True)
        Z, yy, names = d["Z"], d["y"], list(d["labels"])
        print(f"复用嵌入 {Z.shape}")
    else:
        t0 = time.time()
        Z, yy, names = [], [], list(SOURCES)
        for ci, (name, fn) in enumerate(SOURCES.items()):
            cs = chunks(load_wav8k(ROOT / "data" / fn))
            cs = cs[len(cs) // 3: len(cs) // 3 + N_TRAIN + N_TEST]   # 取中间一段，避开开头
            for ch in cs:
                Z.append(mv.embed(ch)[1])
                yy.append(ci)
            print(f"  {name} {len(cs)} 块 ({time.time()-t0:.0f}s)", flush=True)
        Z = np.array(Z, dtype=np.float32)
        yy = np.array(yy)
        np.savez_compressed(cache, Z=Z, y=yy, labels=np.array(names, dtype=object))
    nC = len(names)
    mu, sd = Z.mean(0), Z.std(0) + 1e-6
    Zn = (Z - mu) / sd

    tr, te = [], []
    for c in range(nC):
        idx = np.where(yy == c)[0]
        tr.extend(idx[:N_TRAIN].tolist())
        te.extend(idx[N_TRAIN:N_TRAIN + N_TEST].tolist())
    tr, te = np.array(tr), np.array(te)

    torch.manual_seed(0)
    m = nn.Sequential(nn.Linear(Z.shape[1], 128), nn.ReLU(), nn.Dropout(0.2), nn.Linear(128, nC))
    opt = torch.optim.Adam(m.parameters(), lr=1e-3, weight_decay=1e-4)
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=120)
    lf = nn.CrossEntropyLoss()
    Xt, yt = torch.tensor(Zn[tr]), torch.tensor(yy[tr])
    for ep in range(120):
        perm = torch.randperm(len(Xt))
        for i in range(0, len(perm), 64):
            ii = perm[i:i + 64]
            loss = lf(m(Xt[ii]), yt[ii])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
        sch.step()
    m.eval()
    with torch.no_grad():
        pr = m(torch.tensor(Zn[te])).argmax(1).numpy()
    yte = yy[te]
    acc = float(np.mean(pr == yte))

    print(f"\n6 类（每类 {N_TRAIN} 训练 / {N_TEST} 测试）准确率 {acc:.3f}")
    header = '真实\\预测'.ljust(10)
    print(header + "".join(f"{n:>8s}" for n in names))
    conf = {}
    for c in range(nC):
        row = [int(((yte == c) & (pr == k)).sum()) for k in range(nC)]
        conf[names[c]] = {names[k]: row[k] for k in range(nC)}
        print(f"{names[c]:10s}" + "".join(f"{v:8d}" for v in row))

    # 分不开的组：互相误判 > 30%
    print("\n最容易混的组合（误判率 > 30%）：")
    pairs = []
    for a in range(nC):
        for b in range(nC):
            if a == b:
                continue
            n = int(((yte == a) & (pr == b)).sum())
            tot = int((yte == a).sum())
            if tot and n / tot > 0.3:
                pairs.append((names[a], names[b], round(n / tot, 2)))
                print(f"  {names[a]} → {names[b]}: {n/tot:.0%}")

    out = {"acc": round(acc, 4), "confusion": conf, "confusions": pairs,
           "n_train": N_TRAIN, "n_test": N_TEST}
    (ROOT / "runs" / "wind_taxonomy.json").write_text(
        json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print("\n→ runs/wind_taxonomy.json")


if __name__ == "__main__":
    main()
