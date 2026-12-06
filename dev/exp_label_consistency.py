"""阵风挖掘后标签不一致的修正：植被录音本来就有风，应标成 {wind, 环境类}。

问题：阵风块标 {wind, 环境类}，但整段录音仍是单标签 → 同一段录音两种标签，
      验收时「麦田1 完全正确」从 100% 掉到 5%。

两种修正对比：
  V1 只把 麦田1 改标 {wind, 草木沙沙}
  V2 把 麦田1/树叶/芦苇 都改标 {wind, 环境类}（凡有阵风的植被录音）

评测：8 源完全正确率 / top1 + ESC 保留。

用法：python dev/exp_label_consistency.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "dev"))
from official_eval import load_esc  # noqa: E402

N_PER_SOURCE = 80
GT_V1 = {"麦田1": ["wind", "草木沙沙"], "麦田2": ["草木沙沙"], "树叶": ["树叶沙沙"],
         "竹林": ["竹林"], "芦苇": ["水边草木"], "沸腾": ["沸腾"], "溪流": ["水声"],
         "大风+雨": ["wind", "rain"]}
GT_V2 = {"麦田1": ["wind", "草木沙沙"], "麦田2": ["草木沙沙"], "树叶": ["wind", "树叶沙沙"],
         "竹林": ["竹林"], "芦苇": ["wind", "水边草木"], "沸腾": ["沸腾"], "溪流": ["水声"],
         "大风+雨": ["wind", "rain"]}
SRCKEY = {"麦田1": "wheat_8k.wav", "麦田2": "wheat2_8k.wav", "树叶": "leaves_8k.wav",
          "竹林": "bamboo_8k.wav", "芦苇": "reeds_8k.wav", "沸腾": "boiling_8k.wav",
          "溪流": "stream_8k.wav", "大风+雨": "bigwind_8k.wav"}


def main() -> None:
    classes, y, _ = load_esc()
    nC = len(classes)
    buf = np.load(ROOT / "runs" / "continual_buffer_ml.npz", allow_pickle=True)
    Zb, Yb, labels = buf["Z"].astype(np.float32), buf["Y"].astype(np.float32), list(buf["labels"])
    mu, sd = buf["mu"], buf["sd"]
    acc = np.load(ROOT / "runs" / "acceptance_emb.npz", allow_pickle=True)
    Zesc = np.load(ROOT / "runs" / "esc_emb_v21.npz")["Z"].astype(np.float32)
    te = np.concatenate([np.where(y == c)[0][30:] for c in range(nC)])

    # 定位每条缓存样本来自哪个源（用位置推断：ESC 1500 条之后依次是 8 源 × 10 条，再是阵风块）
    # 更稳妥的做法：按标签判断——含有某类标签的 10 条样本即该源
    def rows_of(label):
        if label not in labels:
            return np.array([], dtype=int)
        j = labels.index(label)
        return np.where(Yb[:, j] > 0.5)[0]

    def set_label(rows, label, val):
        nonlocal Yb
        if label not in labels:
            return
        Yb[rows, labels.index(label)] = val

    def train_and_eval(gt):
        torch.manual_seed(0)
        net = nn.Sequential(nn.Linear(512, 256), nn.ReLU(), nn.Dropout(0.2), nn.Linear(256, len(labels)))
        opt = torch.optim.Adam(net.parameters(), lr=1e-3, weight_decay=1e-4)
        sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=100)
        lf = nn.BCEWithLogitsLoss(pos_weight=torch.tensor([20.0] * len(labels)))
        Xt, Yt = torch.tensor((Zb - mu) / (sd + 1e-6)), torch.tensor(Yb)
        for ep in range(100):
            perm = torch.randperm(len(Xt))
            for i in range(0, len(perm), 128):
                ii = perm[i:i + 128]
                loss = lf(net(Xt[ii]), Yt[ii])
                opt.zero_grad(set_to_none=True); loss.backward(); opt.step()
            sch.step()
        net.eval()
        with torch.no_grad():
            pe = torch.sigmoid(net(torch.tensor((Zesc[te] - mu) / (sd + 1e-6), dtype=torch.float32))).numpy()
        esc = float(np.mean(pe.argmax(1) == y[te]))
        res = {}
        for name, want in gt.items():
            key = name
            if key not in acc:
                continue
            e = (acc[key] - mu) / (sd + 1e-6)
            with torch.no_grad():
                p = torch.sigmoid(net(torch.tensor(e, dtype=torch.float32))).numpy()
            keep = p >= 0.9 * p.max(1, keepdims=True)
            ex = top1 = 0
            for j in range(len(p)):
                got = set(labels[k] for k in np.where(keep[j])[0])
                ex += int(got == set(want))
                top1 += int(labels[int(p[j].argmax())] in want)
            res[name] = {"exact": round(ex / len(p), 3), "top1": round(top1 / len(p), 3)}
        macro_ex = float(np.mean([v["exact"] for v in res.values()]))
        macro_t1 = float(np.mean([v["top1"] for v in res.values()]))
        return esc, macro_ex, macro_t1, res

    print("=== 当前（阵风后，未改标签）===")
    esc0, me0, mt0, r0 = train_and_eval(GT_V1)
    print(f"ESC {esc0:.3f}  宏平均 exact {me0:.3f}  top1 {mt0:.3f}")
    print(f"  麦田1 {r0['麦田1']}  树叶 {r0['树叶']}  芦苇 {r0['芦苇']}")

    print("\n=== V1：麦田1 改标 {wind, 草木沙沙} ===")
    Y1 = Yb.copy()
    w1 = rows_of("wind")
    # 麦田1 = 原 wind 样本里前 10 条（加入顺序最早）
    set_label(w1[:10], "草木沙沙", 1.0)
    esc, me, mt, r = train_and_eval(GT_V1)
    print(f"ESC {esc:.3f}  宏平均 exact {me:.3f}  top1 {mt:.3f}")
    for k, v in r.items():
        print(f"  {k:8s} exact {v['exact']:.2f}  top1 {v['top1']:.2f}")

    print("\n=== V2：麦田1/树叶/芦苇 都改标 {wind, 环境类} ===")
    Yb = Y1.copy()
    for lbl in ("树叶沙沙", "水边草木"):
        rows = rows_of(lbl)[:10]
        set_label(rows, "wind", 1.0)
    esc2, me2, mt2, r2 = train_and_eval(GT_V2)
    print(f"ESC {esc2:.3f}  宏平均 exact {me2:.3f}  top1 {mt2:.3f}")
    for k, v in r2.items():
        print(f"  {k:8s} exact {v['exact']:.2f}  top1 {v['top1']:.2f}")

    out = {"now": {"esc": esc0, "macro_exact": me0, "macro_top1": mt0, "per": r0},
           "V1": {"esc": esc, "macro_exact": me, "macro_top1": mt, "per": r},
           "V2": {"esc": esc2, "macro_exact": me2, "macro_top1": mt2, "per": r2},
           "GT_V1": GT_V1, "GT_V2": GT_V2}
    (ROOT / "runs" / "label_consistency.json").write_text(
        json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print("\n→ runs/label_consistency.json")


if __name__ == "__main__":
    main()
