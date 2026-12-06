"""随机抽样测试：从样本库随机取样本，检查各类是否被「阵风挖掘」影响。

样本库 = ESC 50 类（留出测试集）+ 6 个真实录音类（留出块）

做法：
  每类随机抽 10 条（固定 seed，可复现）
  多标签头部：top1 是否等于该类；该类的概率是否进入报出集合（rel=0.9）
  列出所有失败样本

用法：python dev/random_sample_test.py [--per-class 10] [--seed 7]
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "dev"))
from official_eval import load_esc  # noqa: E402
from learn_new_audio import HEAD  # noqa: E402

REAL = {  # 真实录音类的留出块缓存
    "草木沙沙": "wheat2_8k.wav", "树叶沙沙": "leaves_8k.wav", "竹林": "bamboo_8k.wav",
    "水边草木": "reeds_8k.wav", "沸腾": "boiling_8k.wav", "水声": "stream_8k.wav",
    "wind": "wheat_8k.wav", "rain": "bigwind_8k.wav",
}
ACCEPT_KEYS = {"麦田1": "wheat_8k.wav", "麦田2": "wheat2_8k.wav", "树叶": "leaves_8k.wav",
               "竹林": "bamboo_8k.wav", "芦苇": "reeds_8k.wav", "沸腾": "boiling_8k.wav",
               "溪流": "stream_8k.wav", "大风+雨": "bigwind_8k.wav"}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--per-class", type=int, default=10)
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--rel", type=float, default=0.9)
    a = ap.parse_args()
    rng = np.random.default_rng(a.seed)

    classes, y, _ = load_esc()
    nC = len(classes)
    d = torch.load(HEAD, map_location="cpu", weights_only=False)
    net, labels, mu, sd = d["net"], d["labels"], d["mu"], d["sd"]
    Zesc = np.load(ROOT / "runs" / "esc_emb_v21.npz")["Z"].astype(np.float32)
    acc = np.load(ROOT / "runs" / "acceptance_emb.npz", allow_pickle=True)

    def predict(Z):
        with torch.no_grad():
            return torch.sigmoid(net(torch.tensor((Z - mu) / (sd + 1e-6), dtype=torch.float32))).numpy()

    # 组装抽样
    pool = []          # (真值标签列表, 嵌入, 描述)
    for c in range(nC):
        idx = np.where(y == c)[0][30:]                    # 留出测试集
        pick = rng.choice(idx, size=min(a.per_class, len(idx)), replace=False)
        for i in pick:
            pool.append(([classes[c]], Zesc[i], f"ESC/{classes[c]}#{i}"))
    for src_name, label in (("麦田1", "wind"), ("麦田2", "草木沙沙"), ("树叶", "树叶沙沙"),
                            ("竹林", "竹林"), ("芦苇", "水边草木"), ("沸腾", "沸腾"),
                            ("溪流", "水声"), ("大风+雨", "wind+rain")):
        key = src_name
        if key not in acc:
            continue
        E = acc[key]
        want = label.split("+")
        pick = rng.choice(len(E), size=min(a.per_class, len(E)), replace=False)
        for i in pick:
            pool.append((want, E[i], f"{src_name}#{i}"))

    Zn = np.stack([z for _, z, _ in pool])
    truth = [t for t, _, _ in pool]
    desc = [s for _, _, s in pool]
    p = predict(Zn)
    keep = p >= a.rel * p.max(1, keepdims=True)

    top1_ok = 0
    set_ok = 0
    fails = []
    per_class = {}
    for j, (want, _, s) in enumerate(zip(truth, Zn, desc)):
        got = [labels[k] for k in np.where(keep[j])[0]]
        t1 = labels[int(p[j].argmax())]
        ok1 = t1 in want
        okset = set(want) <= set(got)
        top1_ok += ok1
        set_ok += okset
        key = "+".join(want)
        per_class.setdefault(key, [0, 0, 0])
        per_class[key][0] += 1
        per_class[key][1] += int(ok1)
        per_class[key][2] += int(okset)
        if not okset:
            fails.append(f"{s}: 期望 {want} 得到 {got}")

    n = len(pool)
    print(f"随机抽样 {n} 条（每类 ≤{a.per_class}，seed={a.seed}，rel={a.rel}）")
    print(f"top1 命中 {top1_ok/n:.3f}   标签集合含真值 {set_ok/n:.3f}\n")
    print(f"{'类':14s}{'样本':>5s}{'top1':>7s}{'集合命中':>9s}")
    for k, (c, t, s_) in sorted(per_class.items(), key=lambda kv: kv[1][2] / kv[1][0]):
        print(f"{k:14s}{c:5d}{t/c:7.0%}{s_/c:9.0%}")
    if fails:
        print(f"\n失败的 {len(fails)} 条（前 15）：")
        for f in fails[:15]:
            print("  " + f)

    out = {"n": n, "per_class": a.per_class, "seed": a.seed, "rel": a.rel,
           "top1": round(top1_ok / n, 4), "set_hit": round(set_ok / n, 4),
           "per_label": {k: {"n": v[0], "top1": round(v[1] / v[0], 3),
                             "set": round(v[2] / v[0], 3)} for k, v in per_class.items()},
           "fails": fails[:60]}
    (ROOT / "runs" / "random_sample_test.json").write_text(
        json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print("\n→ runs/random_sample_test.json")


if __name__ == "__main__":
    main()
