"""完整流程：重建 8 源头部 → 记录基线 → 三个源挖阵风 → 对比逐类影响。

步骤：
  1. 重置并重建 56 类头部（8 段真实录音各 10 条）
  2. 记录 ESC 50 类的逐类准确率（基线）
  3. 对 麦田2/树叶/芦苇 各跑一次阵风挖掘（{wind, 环境类} + 等量普通块）
  4. 再记录逐类准确率（之后）
  5. 对比：哪些类受影响、8 源验收是否变化

用法：python dev/exp_gust_full_round.py
"""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent
PY = sys.executable
sys.path.insert(0, str(ROOT / "dev"))
from official_eval import load_esc  # noqa: E402

SOURCES = [
    ("data/wheat_8k.wav", "wind"),
    ("data/wheat2_8k.wav", "草木沙沙"),
    ("data/leaves_8k.wav", "树叶沙沙"),
    ("data/bamboo_8k.wav", "竹林"),
    ("data/reeds_8k.wav", "水边草木"),
    ("data/boiling_8k.wav", "沸腾"),
    ("data/stream_8k.wav", "水声"),
    ("data/bigwind_8k.wav", "wind,rain"),
]
GUSTS = [("data/wheat2_8k.wav", "草木沙沙"), ("data/leaves_8k.wav", "树叶沙沙"),
         ("data/reeds_8k.wav", "水边草木")]


def run(*args):
    r = subprocess.run([PY, "-X", "utf8", "-u", "dev/learn_new_audio.py", *args],
                       cwd=ROOT, capture_output=True, text=True, encoding="utf-8", errors="replace")
    tail = [l for l in (r.stdout or "").strip().splitlines() if l.strip()]
    return tail[-1] if tail else (r.stderr or "")[-200:]


def per_class_acc(tag):
    classes, y, _ = load_esc()
    nC = len(classes)
    d = torch.load(ROOT / "models" / "head-multilabel.pt", map_location="cpu", weights_only=False)
    net, mu, sd = d["net"], d["mu"], d["sd"]
    Z = np.load(ROOT / "runs" / "esc_emb_v21.npz")["Z"].astype(np.float32)
    te = np.concatenate([np.where(y == c)[0][30:] for c in range(nC)])
    with torch.no_grad():
        p = torch.sigmoid(net(torch.tensor((Z[te] - mu) / (sd + 1e-6), dtype=torch.float32))).numpy()
    pr = p.argmax(1)
    per = {}
    for c in range(nC):
        m = y[te] == c
        per[classes[c]] = round(float(np.mean(pr[m] == c)), 3)
    overall = round(float(np.mean(pr == y[te])), 4)
    print(f"[{tag}] ESC 总体 {overall:.3f}")
    return {"overall": overall, "per_class": per}


def main() -> None:
    print("=== 1. 重置并重建 8 源 ===")
    run("--reset")
    for f, lab in SOURCES:
        print(f"  {lab:12s} {run('--file', f, '--labels', lab, '--shots', '10')}")
    base = per_class_acc("基线（无阵风）")

    print("\n=== 2. 三个源挖阵风 ===")
    for f, env in GUSTS:
        print(f"  {env:8s} {run('--gust-from', f, '--env-class', env, '--shots', '30')}")
    after = per_class_acc("挖阵风之后")

    print("\n=== 3. 逐类变化（只列 |Δ| ≥ 0.10）===")
    diffs = []
    for c in base["per_class"]:
        d = after["per_class"][c] - base["per_class"][c]
        if abs(d) >= 0.10:
            diffs.append((c, base["per_class"][c], after["per_class"][c], round(d, 3)))
    for c, b, a, d in sorted(diffs, key=lambda x: x[3]):
        print(f"  {c:20s} {b:.2f} → {a:.2f}  ({d:+.2f})")
    if not diffs:
        print("  没有任何类变化超过 0.10")

    out = {"baseline": base, "after_gust": after, "deltas": diffs}
    (ROOT / "runs" / "gust_full_round.json").write_text(
        json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print("\n→ runs/gust_full_round.json")


if __name__ == "__main__":
    main()
