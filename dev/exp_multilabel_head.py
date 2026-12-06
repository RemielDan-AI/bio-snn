"""多标签持续学习头部：让「大风+雨」同时属于 wind 和 rain。

改动：
  头部从 softmax(CE) → **sigmoid(BCE)**，每条样本一个**多热标签**
  ESC 样本仍是单标签；真实录音样本可给多个：
      大风+雨 → {wind, rain}
      溪流    → {溪流}
      麦田1   → {wind}
      麦田2   → {草木沙沙}
      树叶    → {树叶沙沙}
      竹林    → {竹林}
      芦苇    → {水边草木}
      沸腾    → {沸腾}

评测：
  ESC 500 条：argmax 准确率（与之前可比）
  大风+雨 40 块：{wind, rain} 是否同时报出
  其余 6 源 40 块：top1 是否正确

用法：python dev/exp_multilabel_head.py
"""
from __future__ import annotations

import json
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "dev"))
from official_eval import load_esc  # noqa: E402

POS_W = 20.0
N_SHOT, N_TEST = 10, 40


def main() -> None:
    classes, y, _ = load_esc()
    nC = len(classes)
    Zesc = np.load(ROOT / "runs" / "esc_emb_v21.npz")["Z"].astype(np.float32)
    mu, sd = Zesc.mean(0), Zesc.std(0) + 1e-6
    tr = np.concatenate([np.where(y == c)[0][:30] for c in range(nC)])
    te = np.concatenate([np.where(y == c)[0][30:] for c in range(nC)])

    # 真实录音嵌入（之前已缓存）
    d1 = np.load(ROOT / "runs" / "new_classes_emb.npz", allow_pickle=True)
    d2 = np.load(ROOT / "runs" / "bigwind_stream_emb.npz", allow_pickle=True)
    E1, S1 = d1["E"], [str(s) for s in d1["src"]]
    E2, S2 = d2["E"], [str(s) for s in d2["src"]]
    src_list = S1 + S2
    E_all = np.vstack([E1, E2]).astype(np.float32)

    # 新增类名（从 nC 开始编号）
    new_names = ["草木沙沙", "树叶沙沙", "竹林", "水边草木", "沸腾", "溪流", "大风夹雨"]
    name2id = {n: nC + i for i, n in enumerate(new_names)}
    wind_id = classes.index("wind")
    rain_id = classes.index("rain")

    # 每条真实样本的多热标签
    LABELS = {
        "麦田1": [wind_id],
        "麦田2": [name2id["草木沙沙"]],
        "树叶": [name2id["树叶沙沙"]],
        "竹林": [name2id["竹林"]],
        "芦苇水": [name2id["水边草木"]],
        "沸腾": [name2id["沸腾"]],
        "stream": [name2id["溪流"]],
        "bigwind": [wind_id, rain_id],          # ← 混合样本：风 + 雨
    }

    n_out = nC + len(new_names)

    # 组装训练/测试（ESC 用 n_out 宽的单热，避免维度不匹配）
    Y_esc = np.zeros((len(tr), n_out), dtype=np.float32)
    Y_esc[np.arange(len(tr)), y[tr]] = 1.0
    Ztr_list = [(Zesc[tr] - mu) / sd]
    Ytr_list = [Y_esc]
    Zte_parts, Yte_parts, tag_parts = [], [], []
    for s in set(src_list):
        ii = np.where(np.array(src_list) == s)[0]
        ii_tr, ii_te = ii[:N_SHOT], ii[N_SHOT:N_SHOT + N_TEST]
        lab = np.zeros(n_out, dtype=np.float32)
        lab[LABELS[s]] = 1
        Ztr_list.append((E_all[ii_tr] - mu) / sd)
        Ytr_list.append(np.tile(lab, (len(ii_tr), 1)))
        Zte_parts.append((E_all[ii_te] - mu) / sd)
        Yte_parts.append(np.tile(lab, (len(ii_te), 1)))
        tag_parts += [s] * len(ii_te)

    Ztr = np.vstack(Ztr_list).astype(np.float32)
    Ytr = np.vstack(Ytr_list).astype(np.float32)
    Zte = np.vstack(Zte_parts).astype(np.float32)
    Yte = np.vstack(Yte_parts).astype(np.float32)
    tags = np.array(tag_parts)
    print(f"训练 {Ztr.shape} → {Ytr.shape}（{n_out} 类，多标签）")

    torch.manual_seed(0)
    m = nn.Sequential(nn.Linear(512, 256), nn.ReLU(), nn.Dropout(0.2), nn.Linear(256, n_out))
    opt = torch.optim.Adam(m.parameters(), lr=1e-3, weight_decay=1e-4)
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=100)
    pw = torch.tensor([POS_W] * n_out)
    lf = nn.BCEWithLogitsLoss(pos_weight=pw)
    Xt, Yt = torch.tensor(Ztr), torch.tensor(Ytr)
    t0 = time.time()
    for ep in range(100):
        perm = torch.randperm(len(Xt))
        for i in range(0, len(perm), 128):
            ii = perm[i:i + 128]
            loss = lf(m(Xt[ii]), Yt[ii])
            opt.zero_grad(set_to_none=True); loss.backward(); opt.step()
        sch.step()
    m.eval()
    print(f"训练 {time.time()-t0:.1f}s")

    # ESC 保留（argmax）
    with torch.no_grad():
        pesc = torch.sigmoid(m(torch.tensor((Zesc[te] - mu) / sd))).numpy()
    acc = float(np.mean(pesc.argmax(1) == y[te]))
    rain_acc = float(np.mean(pesc[y[te] == rain_id].argmax(1) == rain_id))

    # 真实样本：相对阈值 rel
    with torch.no_grad():
        pnew = torch.sigmoid(m(torch.tensor(Zte))).numpy()
    mx = pnew.max(1, keepdims=True)

    out = {"esc_argmax": round(acc, 4), "esc_rain": round(rain_acc, 3), "n_classes": n_out}
    print(f"\nESC 500 条 argmax：{acc:.3f}（rain {rain_acc:.2f}）")
    print(f"\n{'源':10s}{'rel':>6s}{'报出的类':>44s}{'命中':>6s}")
    for rel in (0.6, 0.7, 0.8):
        hits, totals = 0, 0
        rows = []
        for s in ("麦田1", "麦田2", "树叶", "竹林", "芦苇水", "沸腾", "stream", "bigwind"):
            mk = tags == s
            if not mk.any():
                continue
            ii = np.where(mk)[0]
            keep = pnew[ii] >= rel * mx[ii]
            top = Counter()
            ok = 0
            for j, k in enumerate(keep):
                labs = np.where(k)[0]
                names = [classes[c] if c < nC else new_names[c - nC] for c in labs]
                top.update(names)
                want = set(LABELS[s])
                got = set(labs.tolist())
                ok += int(want <= got)
            totals += 1
            hits += int(ok / len(ii) > 0.5)
            top3 = ", ".join(f"{k}×{v}" for k, v in top.most_common(3))
            rows.append(f"{s:10s}{rel:6.1f}{top3:>44s}{ok/len(ii):6.0%}")
        print("\n".join(rows))
        out[f"rel{rel}"] = {"sources_ok": hits, "n_sources": totals}
        print(f"  → rel={rel}: {hits}/{totals} 个源的多数样本标签集合正确\n")

    torch.save({"net": m, "labels": classes + new_names, "mu": mu, "sd": sd,
                "multilabel": True}, ROOT / "models" / "head-multilabel.pt")
    (ROOT / "runs" / "multilabel_head.json").write_text(
        json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print("→ models/head-multilabel.pt, runs/multilabel_head.json")


if __name__ == "__main__":
    main()
