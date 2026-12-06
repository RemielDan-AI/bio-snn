"""按 V2 方案重建最终头部：植被录音标 {wind, 环境类}，并挖阵风。

标签规则（V2）：
  麦田1  → {wind, 草木沙沙}
  麦田2  → {草木沙沙}
  树叶   → {wind, 树叶沙沙}
  竹林   → {竹林}
  芦苇   → {wind, 水边草木}
  沸腾   → {沸腾}
  溪流   → {水声}
  大风+雨 → {wind, rain}
  阵风块（低频≥0.55）→ {wind, 所在环境类}
  普通块（低频 0.15~0.30）→ {环境类}

产出：runs/continual_buffer_ml.npz、models/head-multilabel.pt
用法：python dev/build_final_head.py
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
from learn_new_audio import load_wav8k, chunks, low_share, BUFFER, HEAD, fit  # noqa: E402
from new_audio_predict import ModelV21  # noqa: E402

SHOTS = 10
GUST_SHOTS = 30
SOURCES = {
    "麦田1": ("wheat_8k.wav", ["wind", "草木沙沙"]),
    "麦田2": ("wheat2_8k.wav", ["草木沙沙"]),
    "树叶": ("leaves_8k.wav", ["wind", "树叶沙沙"]),
    "竹林": ("bamboo_8k.wav", ["竹林"]),
    "芦苇": ("reeds_8k.wav", ["wind", "水边草木"]),
    "沸腾": ("boiling_8k.wav", ["沸腾"]),
    "溪流": ("stream_8k.wav", ["水声"]),
    "大风+雨": ("bigwind_8k.wav", ["wind", "rain"]),
}
GUST_ENV = {"麦田2": "草木沙沙", "树叶": "树叶沙沙", "芦苇": "水边草木"}


def main() -> None:
    classes, y, _ = load_esc()
    nC = len(classes)
    Zesc = np.load(ROOT / "runs" / "esc_emb_v21.npz")["Z"].astype(np.float32)
    mu, sd = Zesc.mean(0), Zesc.std(0) + 1e-6
    tr = np.concatenate([np.where(y == c)[0][:30] for c in range(nC)])

    new_names = ["草木沙沙", "树叶沙沙", "竹林", "水边草木", "沸腾", "水声"]
    labels = classes + new_names
    n_out = len(labels)
    id_of = {n: i for i, n in enumerate(labels)}

    Ytr = np.zeros((len(tr), n_out), dtype=np.float32)
    Ytr[np.arange(len(tr)), y[tr]] = 1.0
    Zs, Ys = [Zesc[tr]], [Ytr]

    mv = ModelV21()
    t0 = time.time()
    # 各源基础样本
    for name, (fn, labs) in SOURCES.items():
        cs = chunks(load_wav8k(ROOT / "data" / fn))
        mid = len(cs) // 3
        sel = cs[mid: mid + SHOTS] or cs[:SHOTS]
        Z = np.stack([mv.embed(c)[1] for c in sel]).astype(np.float32)
        Yv = np.zeros((len(Z), n_out), dtype=np.float32)
        for l in labs:
            Yv[:, id_of[l]] = 1.0
        Zs.append(Z); Ys.append(Yv)
        print(f"  {name:8s} {labs} ({time.time()-t0:.0f}s)", flush=True)

    # 阵风挖掘
    for name, env in GUST_ENV.items():
        fn = SOURCES[name][0]
        cs = chunks(load_wav8k(ROOT / "data" / fn))
        shares = [low_share(c) for c in cs]
        gust = [c for c, s in zip(cs, shares) if s >= 0.55][:GUST_SHOTS]
        normal = [c for c, s in zip(cs, shares) if 0.15 <= s < 0.30][:GUST_SHOTS]
        Zg = np.stack([mv.embed(c)[1] for c in gust]).astype(np.float32)
        Yg = np.zeros((len(Zg), n_out), dtype=np.float32)
        Yg[:, id_of["wind"]] = 1.0
        Yg[:, id_of[env]] = 1.0
        Zs.append(Zg); Ys.append(Yg)
        if normal:
            Zn = np.stack([mv.embed(c)[1] for c in normal]).astype(np.float32)
            Yn = np.zeros((len(Zn), n_out), dtype=np.float32)
            Yn[:, id_of[env]] = 1.0
            Zs.append(Zn); Ys.append(Yn)
        print(f"  阵风 {name:6s} → {{wind, {env}}} {len(gust)} 块 + 普通 {len(normal)} 块", flush=True)

    Z = np.vstack(Zs).astype(np.float32)
    Y = np.vstack(Ys).astype(np.float32)
    np.savez_compressed(BUFFER, Z=Z, Y=Y, labels=np.array(labels, dtype=object),
                        mu=mu.astype(np.float32), sd=sd.astype(np.float32))
    t1 = time.time()
    net = fit((Z - mu) / (sd + 1e-6), Y, n_out, seed=0)
    torch.save({"net": net, "labels": labels, "mu": mu, "sd": sd, "multilabel": True}, HEAD)
    print(f"\n缓存 {len(Z)} 条 / {n_out} 类；嵌入 {t1-t0:.0f}s + 训练 {time.time()-t1:.1f}s")
    print(f"→ {BUFFER.name}, {HEAD.name}")


if __name__ == "__main__":
    main()
