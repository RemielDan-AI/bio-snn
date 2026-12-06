"""补充统计：我们关心的类在标签序列里的位置。

问题：一条多标签片段里，如果只有 1~2 个标签属于我们的 10 类，它们通常排在第几位？
用法：python dev/probe_label_position.py
"""
from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
OURS = {
    "dog": ["Dog", "Bark"],
    "rain": ["Rain", "Raindrop"],
    "sea_waves": ["Waves_and_surf", "Ocean"],
    "crying_baby": ["Crying_and_sobbing"],
    "clock_tick": ["Clock", "Tick", "Tick-tock"],
    "sneezing": ["Sneeze"],
    "rooster": ["Chicken_and_rooster", "Crow"],
    "crackling_fire": ["Crackle", "Fire"],
    "chirping_birds": ["Chirp_and_tweet", "Bird_vocalization_and_bird_call_and_bird_song"],
    "thunderstorm": ["Thunder", "Thunderstorm"],
}
FLAT = {lab: cls for cls, labs in OURS.items() for lab in labs}


def main() -> None:
    man = [json.loads(l) for l in
           (ROOT / "data" / "pool" / "manifest.jsonl").read_text(encoding="utf-8").splitlines()
           if l.strip()]
    seen, rows = set(), []
    for r in man:
        if r["source"] != "fsd50k" or r["path"] in seen:
            continue
        seen.add(r["path"])
        rows.append(r)

    positions = Counter()
    first_hits = 0
    total = 0
    for r in rows:
        labs = r["orig_labels"]
        hits = [i for i, l in enumerate(labs) if l in FLAT]
        if not hits:
            continue
        total += 1
        positions[min(hits)] += 1
        if hits[0] == 0:
            first_hits += 1
    print(f"含我们类别标签的片段 {total} 条")
    print(f"该类标签排在**第一位**的比例：{first_hits/total:.3f}")
    print("命中类标签的最小位置分布：" + "、".join(
        f"第{k+1}位 {v}" for k, v in sorted(positions.items())[:6]))

    n = sum(positions.values())
    within3 = sum(v for k, v in positions.items() if k <= 2)
    print(f"排在前三位以内的比例：{within3/n:.3f}")


if __name__ == "__main__":
    main()
