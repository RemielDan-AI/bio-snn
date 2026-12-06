"""小样本新类：任务 5 只来 5 条/类时，回放 vs 原型兜底 谁更强？

场景：任务 1–4 各 30 条/类已学完；任务 5（10 类）每类只有 5 条。
三种做法：
  (a) 回放：旧嵌入 + 新类 5 条一起训头部
  (b) 原型兜底：旧头部不动，新类用「嵌入均值最近邻」判断；遇到新类样本先比原型
  (c) 混合：新类 5 条先建原型，同时用回放把头部向新类倾斜（先验加权）

评测：全部 50 类的留出测试集（每类 10 条）。

用法：python dev/exp_continual_fewshot.py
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

N_TASKS, PER_TASK, N_SHOT = 5, 10, 5


def main() -> None:
    classes, y, fold_of = load_esc()
    nC = len(classes)
    F = np.load(ROOT / "runs" / "continual_emb.npz")["F"]
    muF, sdF = F.mean(0), F.std(0) + 1e-6
    Z = ((F - muF) / sdF).astype(np.float32)

    tasks = [list(range(t * PER_TASK, (t + 1) * PER_TASK)) for t in range(N_TASKS)]
    tr_of, te_of = {}, {}
    for c in range(nC):
        idx = np.where(y == c)[0]
        tr_of[c] = idx[:30]
        te_of[c] = idx[30:]

    def head_fit(Ztr, ytr, epochs=80, seed=0):
        torch.manual_seed(seed)
        m = nn.Sequential(nn.Linear(Ztr.shape[1], 256), nn.ReLU(), nn.Dropout(0.2),
                          nn.Linear(256, nC))
        opt = torch.optim.Adam(m.parameters(), lr=1e-3, weight_decay=1e-4)
        sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
        lf = nn.CrossEntropyLoss()
        Xt = torch.tensor(Ztr); yt = torch.tensor(ytr)
        for ep in range(epochs):
            perm = torch.randperm(len(Xt))
            for i in range(0, len(perm), 128):
                ii = perm[i:i + 128]
                loss = lf(m(Xt[ii]), yt[ii])
                opt.zero_grad(set_to_none=True)
                loss.backward()
                opt.step()
            sch.step()
        m.eval()
        return m

    def probs(m, idx):
        with torch.no_grad():
            return torch.softmax(m(torch.tensor(Z[idx])), 1).numpy()

    # 学任务 1–4（回放）
    Zb, yb = [], []
    for t in range(4):
        for c in tasks[t]:
            Zb.append(Z[tr_of[c]]); yb.append(y[tr_of[c]])
    m_old = head_fit(np.vstack(Zb), np.concatenate(yb), seed=1)

    all_te = np.concatenate([te_of[c] for c in range(nC)])
    y_te = y[all_te]

    out = {}
    # 基线：只学任务 1–4
    p0 = probs(m_old, all_te)
    out["只学1-4（对照）"] = {"acc": round(float(np.mean(p0.argmax(1) == y_te)), 4)}

    # (a) 回放：旧 + 新类 5 条
    Zn, yn = [], []
    for c in tasks[4]:
        Zn.append(Z[tr_of[c][:N_SHOT]]); yn.append(y[tr_of[c][:N_SHOT]])
    m_a = head_fit(np.vstack(Zb + Zn), np.concatenate(yb + yn), seed=2)
    pa = probs(m_a, all_te)
    out["回放（旧+新5条）"] = {"acc": round(float(np.mean(pa.argmax(1) == y_te)), 4)}

    # (b) 原型兜底：旧头部不动，新类原型
    proto = np.stack([Z[tr_of[c][:N_SHOT]].mean(0) for c in tasks[4]])
    p_old = p0.copy()
    d = ((Z[all_te][:, None, :] - proto[None]) ** 2).sum(-1)
    nearest = d.argmin(1)
    sim = 1.0 / (1.0 + d.min(1))
    pred_b = p_old.argmax(1).copy()
    use_proto = sim > 0.5            # 原型足够像才采用
    pred_b[use_proto] = np.array(tasks[4])[nearest[use_proto]]
    out["原型兜底（阈值0.5）"] = {"acc": round(float(np.mean(pred_b == y_te)), 4),
                             "proto_used": round(float(use_proto.mean()), 3)}

    # (c) 混合：回放训练 + 原型只在低置信时接管
    conf = pa.max(1)
    pred_c = pa.argmax(1).copy()
    low = conf < 0.5
    pred_c[low] = np.array(tasks[4])[nearest[low]]
    out["混合（回放+低置信走原型）"] = {"acc": round(float(np.mean(pred_c == y_te)), 4),
                                  "proto_used": round(float(low.mean()), 3)}

    for k, v in out.items():
        print(f"{k:26s} {v}")
    (ROOT / "runs" / "continual_fewshot.json").write_text(
        json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print("\n→ runs/continual_fewshot.json")


if __name__ == "__main__":
    main()
