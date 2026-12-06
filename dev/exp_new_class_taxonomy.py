"""按人工语义定义 6 个新类，用 5 条样本各学一次，并检查 ESC 保留。

新类（人工听感 + 实测支撑）：
  wind      麦田1（风明显）        —— 真·呼呼大风的样本还没有
  草木沙沙   麦田2
  树叶沙沙   树叶（高频 22.5%，清脆）
  竹林      竹林（每 5 秒约 1 次砰，13 dB 突起）
  芦苇水边   芦苇（实测每 5 秒 2 次瞬态、19 dB，比竹林更杂）
  沸腾      沸腾

协议：冻结主干 + 回放；每个新类 5 条训练，40 条测试（取录音中段，与训练不重叠）。

用法：python dev/exp_new_class_taxonomy.py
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
from official_eval import load_esc  # noqa: E402
from learn_new_audio import load_wav8k, chunks  # noqa: E402
from new_audio_predict import ModelV21  # noqa: E402

NEW = {"麦田1": "wind", "麦田2": "草木沙沙", "树叶": "树叶沙沙",
       "竹林": "竹林", "芦苇水": "芦苇水边", "沸腾": "沸腾"}
FILES = {"麦田1": "wheat_8k.wav", "麦田2": "wheat2_8k.wav", "树叶": "leaves_8k.wav",
         "竹林": "bamboo_8k.wav", "芦苇水": "reeds_8k.wav", "沸腾": "boiling_8k.wav"}
N_SHOT, N_TEST = 5, 40


def main() -> None:
    classes, y, _ = load_esc()
    nC = len(classes)
    Zesc = np.load(ROOT / "runs" / "esc_emb_v21.npz")["Z"].astype(np.float32)
    mu, sd = Zesc.mean(0), Zesc.std(0) + 1e-6
    tr = np.concatenate([np.where(y == c)[0][:30] for c in range(nC)])
    te = np.concatenate([np.where(y == c)[0][30:] for c in range(nC)])

    cache = ROOT / "runs" / "new_classes_emb.npz"
    if cache.exists():
        d = np.load(cache, allow_pickle=True)
        E, lab_src = d["E"], list(d["src"])
        print(f"复用嵌入 {E.shape}")
    else:
        mv = ModelV21()
        E, lab_src = [], []
        t0 = time.time()
        for src, fn in FILES.items():
            cs = chunks(load_wav8k(ROOT / "data" / fn))
            mid = len(cs) // 3
            cs = cs[mid: mid + N_SHOT + N_TEST]
            for ch in cs:
                E.append(mv.embed(ch)[1])
                lab_src.append(src)
            print(f"  {src}: {len(cs)} 块 ({time.time()-t0:.0f}s)", flush=True)
        E = np.array(E, dtype=np.float32)
        lab_src = np.array(lab_src, dtype=object)
        np.savez_compressed(cache, E=E, src=lab_src)

    srcs = list(NEW)
    newname = [NEW[s] for s in srcs]
    # 新类标签从 nC 开始
    new_lab = np.array([nC + srcs.index(s) for s in lab_src])

    # 训练集：ESC 30/类 + 每新类前 5 条
    idx_tr, idx_te, lab_tr, lab_te = [], [], [], []
    for i, s in enumerate(srcs):
        ii = np.where(lab_src == s)[0]
        idx_tr.extend(ii[:N_SHOT].tolist())
        idx_te.extend(ii[N_SHOT:N_SHOT + N_TEST].tolist())
        lab_tr.extend([nC + i] * N_SHOT)
        lab_te.extend([nC + i] * (N_TEST))
    E_new_tr = (E[idx_tr] - mu) / sd
    E_new_te = (E[idx_te] - mu) / sd
    Ztr = np.vstack([(Zesc[tr] - mu) / sd, E_new_tr])
    ytr = np.concatenate([y[tr], np.array(lab_tr)])

    torch.manual_seed(0)
    n_out = nC + len(srcs)
    m = nn.Sequential(nn.Linear(512, 256), nn.ReLU(), nn.Dropout(0.2), nn.Linear(256, n_out))
    opt = torch.optim.Adam(m.parameters(), lr=1e-3, weight_decay=1e-4)
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=80)
    lf = nn.CrossEntropyLoss()
    Xt, yt = torch.tensor(Ztr), torch.tensor(ytr)
    t0 = time.time()
    for ep in range(80):
        perm = torch.randperm(len(Xt))
        for i in range(0, len(perm), 128):
            ii = perm[i:i + 128]
            loss = lf(m(Xt[ii]), yt[ii])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
        sch.step()
    m.eval()
    print(f"头部训练 {time.time()-t0:.1f}s（{len(Ztr)} 条 / {n_out} 类）")

    # ESC 保留
    with torch.no_grad():
        pr = m(torch.tensor((Zesc[te] - mu) / sd)).argmax(1).numpy()
    esc_acc = float(np.mean(pr == y[te]))
    # 新类
    with torch.no_grad():
        prn = m(torch.tensor(E_new_te)).argmax(1).numpy()
    yte = np.array(lab_te)
    new_acc = float(np.mean(prn == yte))

    print(f"\nESC 500 条测试：{esc_acc:.3f}")
    print(f"新类 {N_TEST}×6 测试：{new_acc:.3f}")
    print(f"{'类':10s}" + "".join(f"{n:>10s}" for n in newname))
    conf = {}
    for i, n in enumerate(newname):
        c = nC + i
        row = [int(((yte == c) & (prn == k)).sum()) for k in range(nC, nC + len(srcs))]
        conf[n] = {newname[k - nC]: row[k - nC] for k in range(nC, nC + len(srcs))}
        print(f"{n:10s}" + "".join(f"{v:10d}" for v in row))

    out = {"esc_retention": round(esc_acc, 4), "new_class_acc": round(new_acc, 4),
           "n_shot": N_SHOT, "classes": newname, "confusion": conf,
           "note": "wind 目前用麦田1 代替，真正的呼呼大风样本缺失"}
    (ROOT / "runs" / "new_class_taxonomy.json").write_text(
        json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print("\n→ runs/new_class_taxonomy.json")


if __name__ == "__main__":
    main()
