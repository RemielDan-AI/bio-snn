"""打印统一样本池的合并统计（读 runs/pool_stats.json + data/pool/manifest.jsonl）。"""
from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def main() -> None:
    d = json.load(open(ROOT / "runs" / "pool_stats.json", encoding="utf-8"))
    src, can, merged = d["per_source_raw"], d["per_source_canon"], d["merged"]
    man = [json.loads(l) for l in
           (ROOT / "data" / "pool" / "manifest.jsonl").read_text(encoding="utf-8").splitlines()
           if l.strip()]

    print(f"{'类':16s} {'ESC50':>6s} {'US8K':>6s} {'real':>5s} {'FSD50K':>7s} {'合计':>6s}")
    for cls, tot in sorted(merged.items(), key=lambda kv: -kv[1]):
        if tot <= 40:
            continue
        print(f"{cls:16s} {src.get('esc50', {}).get(cls, 0):6d} "
              f"{can.get('us8k', {}).get(cls, 0):6d} "
              f"{src.get('real', {}).get(cls, 0):5d} "
              f"{can.get('fsd50k', {}).get(cls, 0):7d} {tot:6d}")

    only_esc = sum(1 for v in merged.values() if v == 40)
    print(f"\n只有 ESC-50 的类：{only_esc} 个（各 40 条）")
    fsd = [r for r in man if r["source"] == "fsd50k"]
    print("FSD50K 抽取片段的标签数分布：",
          dict(sorted(Counter(r["n_labels"] for r in fsd).items())))
    for k in (1, 2, 3):
        n = sum(1 for r in fsd if r["n_labels"] <= k)
        print(f"  n_labels<={k}: {n} / {len(fsd)}")
    print("\n各来源：")
    for s, c in src.items():
        print(f"  {s:8s} {sum(c.values()):6d} 条 / {len(c)} 类")


if __name__ == "__main__":
    main()
