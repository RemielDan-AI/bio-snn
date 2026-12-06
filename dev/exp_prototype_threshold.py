"""校准「原型兜底」的阈值：让 1~5 条新类真正起作用。

做法（用已缓存的 512 维嵌入）：
  1. 每类取前 5 条建原型，剩余 10 条做测试
  2. 算两种相似度：
       s_dist = 1 / (1 + ‖z−p‖²)          （欧氏，之前用的就是它）
       s_cos  = cos(z, p) / 2 + 0.5        （余弦，映射到 0~1）
  3. 先看两种相似度的可分性（同类的 s  vs  最近错类的 s）→ 选好的那个
  4. 在「任务 1–4 已学、任务 5 只有 5 条」场景下扫阈值：
       若 max s ≥ τ → 用原型判定；否则用头部
     报总体 ACC、任务 5 ACC、原型使用率

用法：python dev/exp_prototype_threshold.py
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

PER_TASK, N_SHOT = 10, 5


def main() -> None:
    classes, y, fold_of = load_esc()
    nC = len(classes)
    F = np.load(ROOT / "runs" / "continual_emb.npz")["F"]
    Z = ((F - F.mean(0)) / (F.std(0) + 1e-6)).astype(np.float32)
    tasks = [list(range(t * PER_TASK, (t + 1) * PER_TASK)) for t in range(5)]

    proto_idx = {c: np.where(y == c)[0][:N_SHOT] for c in range(nC)}
    test_idx = {c: np.where(y == c)[0][30:40] for c in range(nC)}

    # 原型矩阵（全部 50 类，模拟「每类只有 5 条」）
    P = np.stack([Z[proto_idx[c]].mean(0) for c in range(nC)])
    Pn = P / (np.linalg.norm(P, axis=1, keepdims=True) + 1e-9)

    def sims(idx):
        z = Z[idx]
        d = ((z[:, None, :] - P[None]) ** 2).sum(-1)
        s_dist = 1.0 / (1.0 + d)
        zn = z / (np.linalg.norm(z, axis=1, keepdims=True) + 1e-9)
        s_cos = (zn @ Pn.T) / 2 + 0.5
        return s_dist, s_cos, d

    # ---- 可分性：同类 vs 最近错类 ----
    print("=== 相似度可分性（测试样本 vs 原型）===")
    stats = {}
    for name, si in (("s_dist", 0), ("s_cos", 1)):
        pos, neg = [], []
        for c in range(nC):
            idx = test_idx[c]
            s = sims(idx)[si]
            pos.append(s[:, c])
            s2 = s.copy(); s2[:, c] = -1
            neg.append(s2.max(1))
        pos, neg = np.concatenate(pos), np.concatenate(neg)
        auc = float(np.mean(pos[:, None] > neg[None, :][:200]))  # 采样近似
        stats[name] = {"pos_median": round(float(np.median(pos)), 3),
                       "neg_median": round(float(np.median(neg)), 3),
                       "auc_approx": round(auc, 3)}
        print(f"  {name}: 同类中位 {np.median(pos):.3f}  最近错类中位 {np.median(neg):.3f}  AUC≈{auc:.3f}")

    best = max(stats, key=lambda k: stats[k]["auc_approx"])
    si = 0 if best == "s_dist" else 1
    print(f"→ 采用 {best}（AUC 更高）")

    # ---- 头部：任务 1–4 训练 ----
    tr_idx = np.concatenate([np.where(y == c)[0][:30] for c in range(40)])
    torch.manual_seed(1)
    m = nn.Sequential(nn.Linear(Z.shape[1], 256), nn.ReLU(), nn.Dropout(0.2), nn.Linear(256, nC))
    opt = torch.optim.Adam(m.parameters(), lr=1e-3, weight_decay=1e-4)
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=80)
    lf = nn.CrossEntropyLoss()
    Xt, yt = torch.tensor(Z[tr_idx]), torch.tensor(y[tr_idx])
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

    all_te = np.concatenate([test_idx[c] for c in range(nC)])
    y_te = y[all_te]
    with torch.no_grad():
        p_head = torch.softmax(m(torch.tensor(Z[all_te])), 1).numpy()
    pred_head = p_head.argmax(1)

    s_all = sims(all_te)[si]
    s_max = s_all.max(1)
    pred_proto = s_all.argmax(1)
    is_task5 = np.isin(y_te, tasks[4])

    out = {"best_sim": best, "sep": stats,
           "head_only": round(float(np.mean(pred_head == y_te)), 4),
           "head_task5": round(float(np.mean(pred_head[is_task5] == y_te[is_task5])), 4),
           "proto_only": round(float(np.mean(pred_proto == y_te)), 4),
           "proto_task5": round(float(np.mean(pred_proto[is_task5] == y_te[is_task5])), 4)}
    print(f"\n仅头部      ACC {out['head_only']:.3f}  任务5 {out['head_task5']:.3f}")
    print(f"仅原型      ACC {out['proto_only']:.3f}  任务5 {out['proto_task5']:.3f}")
    print(f"\n{'τ':>6s}{'总体ACC':>9s}{'任务5':>8s}{'原型使用率':>10s}{'任务5命中率':>11s}")
    grid = []
    for tau in np.arange(0.3, 1.01, 0.05):
        use = s_max >= tau
        pred = pred_head.copy()
        pred[use] = pred_proto[use]
        acc = float(np.mean(pred == y_te))
        t5 = float(np.mean(pred[is_task5] == y_te[is_task5]))
        grid.append({"tau": round(float(tau), 2), "acc": round(acc, 4),
                     "task5_acc": round(t5, 4), "proto_use": round(float(use.mean()), 3)})
        print(f"{tau:6.2f}{acc:9.3f}{t5:8.3f}{use.mean():10.3f}{t5:11.3f}")
    out["grid"] = grid

    best_row = max(grid, key=lambda r: r["acc"])
    out["best_tau"] = best_row
    print(f"\n最佳 τ = {best_row['tau']}（ACC {best_row['acc']:.3f}，任务5 {best_row['task5_acc']:.3f}，"
          f"原型使用率 {best_row['proto_use']:.3f}）")
    (ROOT / "runs" / "prototype_threshold.json").write_text(
        json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print("\n→ runs/prototype_threshold.json")


if __name__ == "__main__":
    main()
