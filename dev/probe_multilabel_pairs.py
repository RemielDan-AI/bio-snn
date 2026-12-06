"""检查池里「一段音频同时属于我们两个类」的情况。"""
from __future__ import annotations

import json
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
OURS = {"dog", "rain", "sea_waves", "crying_baby", "clock_tick",
        "sneezing", "rooster", "crackling_fire", "chirping_birds", "thunderstorm"}


def main() -> None:
    man = [json.loads(l) for l in
           (ROOT / "data" / "pool" / "manifest.jsonl").read_text(encoding="utf-8").splitlines()
           if l.strip()]
    fsd = [r for r in man if r["source"] == "fsd50k"]
    print(f"manifest 里 fsd 行数 {len(fsd)}")
    per_file = defaultdict(set)
    for r in fsd:
        if r["class"] in OURS:
            per_file[Path(r["path"]).name].add(r["class"])
    print(f"涉及我们 10 类的不同文件数 {len(per_file)}")
    multi = {k: v for k, v in per_file.items() if len(v) > 1}
    print(f"其中同属 2 个及以上类的文件数 {len(multi)}")
    combos = Counter(tuple(sorted(v)) for v in multi.values())
    for k, v in combos.most_common(10):
        print("  ", k, v)
    # 举例
    for k, v in list(multi.items())[:5]:
        row = next(r for r in fsd if Path(r["path"]).name == k)
        print(f"   例：{k[:60]} → {sorted(v)}  原始标签 {row.get('orig_labels')}")


if __name__ == "__main__":
    main()
