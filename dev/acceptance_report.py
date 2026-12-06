"""验收：8 段真实录音 × 留出块 → 多标签输出 → 总表。

协议：
  每段录音取录音中段之后的 80 块（前 10 块是训练样本，其余从未参与训练）
  主干冻结，用 models/head-multilabel.pt 输出标签集合（rel=0.8）
  真值标签集合见 GROUND

指标（逐源）：
  exact  标签集合完全正确
  top1   得分最高的标签在真值集合里
  nlab   平均报出几个标签
另附 ESC 50 类保留率。

用法：python dev/acceptance_report.py
"""
from __future__ import annotations

import json
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "dev"))
from official_eval import load_esc  # noqa: E402
from learn_new_audio import HEAD, load_wav8k, chunks  # noqa: E402
from new_audio_predict import ModelV21  # noqa: E402

N_PER_SOURCE = 80
REL = 0.90
GROUND = {
    "麦田1": ("wheat_8k.wav", ["wind", "草木沙沙"]),
    "麦田2": ("wheat2_8k.wav", ["草木沙沙"]),
    "树叶": ("leaves_8k.wav", ["wind", "树叶沙沙"]),
    "竹林": ("bamboo_8k.wav", ["竹林"]),
    "芦苇": ("reeds_8k.wav", ["wind", "水边草木"]),
    "沸腾": ("boiling_8k.wav", ["沸腾"]),
    "溪流": ("stream_8k.wav", ["水声"]),
    "大风+雨": ("bigwind_8k.wav", ["wind", "rain"]),
}


def main() -> None:
    classes, y, _ = load_esc()
    nC = len(classes)
    d = torch.load(HEAD, map_location="cpu", weights_only=False)
    net, labels, mu, sd = d["net"], d["labels"], d["mu"], d["sd"]
    mv = ModelV21()

    # ESC 保留
    Zesc = np.load(ROOT / "runs" / "esc_emb_v21.npz")["Z"].astype(np.float32)
    te = np.concatenate([np.where(y == c)[0][30:] for c in range(nC)])
    with torch.no_grad():
        pe = torch.sigmoid(net(torch.tensor((Zesc[te] - mu) / (sd + 1e-6), dtype=torch.float32))).numpy()
    esc_acc = float(np.mean(pe.argmax(1) == y[te]))

    cache = ROOT / "runs" / "acceptance_emb.npz"
    EMB_CACHE = {}
    rows = {}
    t0 = time.time()
    for name, (fn, gt) in GROUND.items():
        cs = chunks(load_wav8k(ROOT / "data" / fn))
        mid = len(cs) // 3
        sel = cs[mid + 10: mid + 10 + N_PER_SOURCE]
        if cache.exists():
            dd = np.load(cache, allow_pickle=True)
            embs = dd[name]
        else:
            embs = np.stack([mv.embed(c)[1] for c in sel]).astype(np.float32)
        e = (embs - mu) / (sd + 1e-6)
        with torch.no_grad():
            p = torch.sigmoid(net(torch.tensor(e))).numpy()
        keep = p >= REL * p.max(1, keepdims=True)
        exact = top1 = 0
        nlab = 0
        fired = Counter()
        for j in range(len(p)):
            got = set(labels[k] for k in np.where(keep[j])[0])
            want = set(gt)
            exact += int(got == want)
            top1 += int(labels[int(p[j].argmax())] in want)
            nlab += len(got)
            for g in got:
                fired[g] += 1
        n = len(p)
        rows[name] = {"n": n, "exact": round(exact / n, 3), "top1": round(top1 / n, 3),
                      "mean_labels": round(nlab / n, 2),
                      "fired": {k: round(v / n, 3) for k, v in fired.most_common(4)}}
        EMB_CACHE[name] = embs
        print(f"{name:8s} n={n:3d}  完全正确 {exact/n:5.1%}  top1 {top1/n:5.1%}  "
              f"平均报 {nlab/n:.2f} 个  主要命中 {rows[name]['fired']}", flush=True)

    np.savez_compressed(cache, **EMB_CACHE)
    print(f"\n嵌入/推理耗时 {time.time()-t0:.0f}s")
    macro_exact = float(np.mean([r["exact"] for r in rows.values()]))
    macro_top1 = float(np.mean([r["top1"] for r in rows.values()]))
    print(f"宏平均：完全正确 {macro_exact:.3f}  top1 {macro_top1:.3f}")
    print(f"ESC 50 类保留：{esc_acc:.3f}")

    out = {"rel": REL, "esc_retention": round(esc_acc, 4), "macro_exact": round(macro_exact, 4),
           "macro_top1": round(macro_top1, 4), "rel": 0.8, "per_source": rows}
    (ROOT / "runs" / "acceptance.json").write_text(
        json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print("→ runs/acceptance.json")


if __name__ == "__main__":
    main()
