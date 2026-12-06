"""用「阵风片段」制造 wind 样本：不找台风，从现有录音里挑低频强的块。

依据 runs/wind_scan.json：低频占比 >45% 的块其实不少——
  麦田2 75 块（最高 92.2%）、树叶 280 块、芦苇 289 块（最高都 63.5%）
这些块的低频（50–400 Hz）占主导，像是风刮过的瞬间。

做法：
  1. 从 麦田2 / 树叶 / 芦苇 里各挑低频占比 ≥ 0.55 的块（最多 30 块/源）
  2. 标成 {wind}（单标签）加入训练
  3. 评测：
     - ESC 500 条保留、其中 wind 类准确率
     - 阵风块 → 是否判成 wind
     - 原录音的普通块 → 是否仍判成各自类别

用法：python dev/exp_gust_as_wind.py
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from scipy.io import wavfile
from scipy.signal import butter, filtfilt

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "dev"))
from official_eval import load_esc  # noqa: E402
from learn_new_audio import HEAD, load_wav8k, chunks  # noqa: E402
from new_audio_predict import ModelV21  # noqa: E402

SR = 8000
GUST_SOURCES = {"wheat2_8k.wav": "草木沙沙", "leaves_8k.wav": "树叶沙沙", "reeds_8k.wav": "水边草木"}
LOW_THR = 0.55


def low_share(c):
    c = c / (np.abs(c).max() + 1e-9)
    e = []
    for lo, hi in ((50, 400), (400, 1500), (1600, 3200)):
        b, a = butter(2, [max(20, lo) / (SR / 2), min(hi, SR / 2 - 1) / (SR / 2)], btype="band")
        e.append((filtfilt(b, a, c) ** 2).mean())
    e = np.array(e) + 1e-12
    return float(e[0] / e.sum())


def main() -> None:
    classes, y, _ = load_esc()
    nC = len(classes)
    wind_id = classes.index("wind")
    d = torch.load(HEAD, map_location="cpu", weights_only=False)
    net0, labels, mu, sd = d["net"], d["labels"], d["mu"], d["sd"]
    mv = ModelV21()

    Zesc = np.load(ROOT / "runs" / "esc_emb_v21.npz")["Z"].astype(np.float32)
    tr = np.concatenate([np.where(y == c)[0][:30] for c in range(nC)])
    te = np.concatenate([np.where(y == c)[0][30:] for c in range(nC)])
    Ytr = np.zeros((len(tr), len(labels)), dtype=np.float32)
    Ytr[np.arange(len(tr)), y[tr]] = 1.0

    # 现有缓存（含 8 源真实录音）
    buf = np.load(ROOT / "runs" / "continual_buffer_ml.npz", allow_pickle=True)
    Zb, Yb = buf["Z"].astype(np.float32), buf["Y"].astype(np.float32)

    # 挑阵风块
    t0 = time.time()
    gust_Z, gust_info = [], []
    normal_Z, normal_info = [], []
    for fn, cls in GUST_SOURCES.items():
        cs = chunks(load_wav8k(ROOT / "data" / fn))
        cls_id = labels.index(cls)
        picked = 0
        for i, c in enumerate(cs):
            ls = low_share(c)
            if ls >= LOW_THR and picked < 30:
                gust_Z.append(mv.embed(c)[1]); picked += 1
                gust_info.append({"src": fn, "chunk": i, "low": round(ls, 3)})
            elif 0.15 <= ls < 0.30 and sum(1 for x in normal_info if x["src"] == fn) < 30:
                normal_Z.append((mv.embed(c)[1], cls_id))
                normal_info.append({"src": fn, "chunk": i, "low": round(ls, 3)})
        print(f"  {fn}: 阵风块 {picked}", flush=True)
    gust_Z = np.array(gust_Z, dtype=np.float32)
    norm_Z = np.array([z for z, _ in normal_Z], dtype=np.float32)
    norm_y = np.array([c for _, c in normal_Z])
    print(f"阵风块 {len(gust_Z)}，对照普通块 {len(norm_Z)}，嵌入耗时 {time.time()-t0:.0f}s")

    # 训练：原缓存 + 阵风块(wind)
    # 阵风块 = {wind, 它所在环境的类}（多标签，避免与本录音普通块矛盾）
    Yg = np.zeros((len(gust_Z), len(labels)), dtype=np.float32)
    env_ids = [labels.index(GUST_SOURCES[g["src"]]) for g in gust_info]
    for k, eid in enumerate(env_ids):
        Yg[k, wind_id] = 1.0
        Yg[k, eid] = 1.0
    Yn = np.zeros((len(norm_Z), len(labels)), dtype=np.float32)
    Yn[np.arange(len(norm_Z)), norm_y] = 1.0
    Z = np.vstack([Zb, gust_Z, norm_Z])
    Y = np.vstack([Yb, Yg, Yn])
    Zn = (Z - mu) / (sd + 1e-6)
    torch.manual_seed(0)
    net = nn.Sequential(nn.Linear(512, 256), nn.ReLU(), nn.Dropout(0.2), nn.Linear(256, len(labels)))
    opt = torch.optim.Adam(net.parameters(), lr=1e-3, weight_decay=1e-4)
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=100)
    lf = nn.BCEWithLogitsLoss(pos_weight=torch.tensor([20.0] * len(labels)))
    Xt, Yt = torch.tensor(Zn), torch.tensor(Y)
    for ep in range(100):
        perm = torch.randperm(len(Xt))
        for i in range(0, len(perm), 128):
            ii = perm[i:i + 128]
            loss = lf(net(Xt[ii]), Yt[ii])
            opt.zero_grad(set_to_none=True); loss.backward(); opt.step()
        sch.step()
    net.eval()

    def pred(z):
        e = (z - mu) / (sd + 1e-6)
        with torch.no_grad():
            p = torch.sigmoid(net(torch.tensor(e, dtype=torch.float32))).numpy()
        return p

    # 评测
    pe = pred(Zesc[te])
    esc = float(np.mean(pe.argmax(1) == y[te]))
    wind_acc = float(np.mean(pe[y[te] == wind_id].argmax(1) == wind_id))
    def fired_set(p, rel=0.9):
        return set(labels[k] for k in np.where(p >= rel * p.max())[0])
    pg = pred(gust_Z)
    # 阵风应同时报出 wind 和它所在环境的类
    gust_as_wind = float(np.mean([("wind" in fired_set(p)) for p in pg]))
    gust_both = float(np.mean([("wind" in fired_set(p)) and
                               (labels[e] in fired_set(p)) for p, e in zip(pg, env_ids)]))
    pn = pred(norm_Z)
    norm_ok = float(np.mean([labels[nc] in fired_set(p) for p, nc in zip(pn, norm_y)]))
    norm_no_wind = float(np.mean(["wind" not in fired_set(p) for p in pn]))

    print(f"\nESC 保留 {esc:.3f}（wind 类 {wind_acc:.3f}）")
    print(f"阵风块判成 wind：{gust_as_wind:.1%}（{len(gust_Z)} 块）")
    print(f"普通块含原类：{norm_ok:.1%}，其中不含 wind：{norm_no_wind:.1%}（{len(norm_Z)} 块）")
    print(f"阵风块同时报出 wind + 环境类：{gust_both:.1%}")
    out = {"esc": round(esc, 4), "esc_wind": round(wind_acc, 3), "gust_both": round(gust_both, 3),
           "normal_no_wind": round(norm_no_wind, 3),
           "gust_as_wind": round(gust_as_wind, 3), "normal_kept": round(norm_ok, 3),
           "n_gust": len(gust_Z), "n_normal": len(norm_Z), "low_thr": LOW_THR}
    (ROOT / "runs" / "gust_as_wind.json").write_text(
        json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print("\n→ runs/gust_as_wind.json")


if __name__ == "__main__":
    main()
