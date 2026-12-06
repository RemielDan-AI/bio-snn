"""统计各数据集的类别与样本量，并看重叠。

数据：
  ESC-50     2000 条 / 50 类 / 每类 40（5 秒，22.05 kHz）
  UrbanSound8K 8732 条 / 10 类 / 官方 10 折（≤4 秒，44.1 kHz）
  FSD50K     51k 条 / 200 类（AudioSet 标签，多标签）
  snn-audio 真实录音 6 条 20 分钟（5 类）

输出：runs/dataset_stats.json + 控制台表格 + docs/DATASET-STATS.md

用法：python dev/dataset_stats.py
"""
from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parent.parent
AUDIO = ROOT.parent / "audio-cnn"
ESC = AUDIO / "data" / "ESC-50-master"
US8K = ROOT / "data" / "us8k_wav"
FSD = ROOT / "data" / "fsd50k"
REAL = ROOT / "data" / "data"

SNN10 = ["dog", "rain", "sea_waves", "crying_baby", "clock_tick",
         "sneezing", "rooster", "crackling_fire", "chirping_birds", "thunderstorm"]

# ESC-50 名 → FSD50K(AudioSet) 标签名（人工对齐，只覆盖 SNN 用的 10 类）
FSD_ALIAS = {
    "dog": ["Dog"],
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
# ESC-50 名 → UrbanSound8K 类名
US8K_ALIAS = {
    "dog": ["dog_bark"],
    "siren": ["siren"],
    "car_horn": ["car_horn"],
    "rain": [], "sea_waves": [], "crying_baby": [], "clock_tick": [],
    "sneezing": [], "rooster": [], "crackling_fire": [], "chirping_birds": [],
    "thunderstorm": [],
}


def esc50() -> dict:
    import csv

    rows = list(csv.DictReader(open(ESC / "meta" / "esc50.csv", encoding="utf-8")))
    counts = Counter(r["category"] for r in rows)
    return {"n": len(rows), "classes": len(counts), "counts": dict(counts),
            "min": min(counts.values()), "max": max(counts.values())}


def us8k() -> dict:
    man = US8K / "labels.jsonl"
    rows = [json.loads(l) for l in man.read_text(encoding="utf-8").splitlines() if l.strip()]
    counts = Counter(r["label"] for r in rows)
    dur = sum((r.get("end", 0) - r.get("start", 0)) for r in rows)
    folds = Counter(int(r.get("fold", 0)) for r in rows)
    return {"n": len(rows), "classes": len(counts), "counts": dict(counts),
            "hours": round(dur / 3600, 2), "folds": dict(sorted(folds.items()))}


def fsd50k() -> dict:
    cache = ROOT / "runs" / "fsd50k_counts.json"
    if cache.exists():
        import json as _json
        return _json.loads(cache.read_text(encoding="utf-8"))
    shards = sorted(FSD.glob("*.parquet"))
    label_counts = Counter()
    label_sets = Counter()
    splits = Counter()
    n = 0
    for sh in shards:
        t = pq.read_table(sh, columns=["labels", "split"])
        for lab, spl in zip(t.column("labels").to_pylist(), t.column("split").to_pylist()):
            n += 1
            splits[spl] += 1
            if not lab:
                continue
            parts = [p.strip() for p in str(lab).split(",") if p.strip()]
            label_sets[len(parts)] += 1
            for p in parts:
                label_counts[p] += 1
    res = {"n": n, "classes": len(label_counts), "counts": dict(label_counts),
           "labels_per_clip": dict(sorted(label_sets.items())), "splits": dict(splits)}
    cache.parent.mkdir(parents=True, exist_ok=True)
    cache.write_text(__import__("json").dumps(res, ensure_ascii=False), encoding="utf-8")
    return res


def real() -> dict:
    files = sorted(REAL.glob("*.wav"))
    mapping = {"rain": "rain", "wave": "sea_waves", "clock_fast": "clock_tick",
               "clock_slow": "clock_tick", "birds": "chirping_birds",
               "crackle": "crackling_fire"}
    per = Counter(mapping.get(f.stem, "?") for f in files)
    return {"n": len(files), "minutes": round(len(files) * 20, 0), "counts": dict(per)}


def main() -> None:
    e, u, f, r = esc50(), us8k(), fsd50k(), real()

    print("== 总览 ==")
    print(f"{'数据集':14s} {'样本数':>8s} {'类别数':>6s} {'每类最少':>8s} {'每类最多':>8s} {'时长':>10s}")
    rows = [
        ("ESC-50", e["n"], e["classes"], e["min"], e["max"], f"{e['n']*5/3600:.1f} h"),
        ("UrbanSound8K", u["n"], u["classes"], min(u["counts"].values()),
         max(u["counts"].values()), f"{u['hours']} h"),
        ("FSD50K", f["n"], f["classes"], min(f["counts"].values()),
         max(f["counts"].values()), "—"),
        ("真实录音(6 条)", r["n"], len(r["counts"]), "—", "—",
         f"{int(r['minutes'])} min"),
    ]
    for name, n, c, lo, hi, dur in rows:
        print(f"{name:14s} {n:8d} {c:6d} {str(lo):>8s} {str(hi):>8s} {dur:>10s}")

    print("\n== FSD50K 的标签密度 ==")
    for k, v in f["labels_per_clip"].items():
        print(f"  {k} 个标签：{v} 条")
    print(f"  划分：{f['splits']}")

    print("\n== FSD50K 最多的 15 类 ==")
    for name, c in Counter(f["counts"]).most_common(15):
        print(f"  {name:45s} {c}")

    print("\n== SNN 用的 10 类：三个数据集各有多少 ==")
    print(f"{'ESC-50 类':16s} {'ESC-50':>7s} {'US8K':>16s} {'FSD50K':>8s}")
    table = []
    for cls in SNN10:
        us = sum(u["counts"].get(a, 0) for a in US8K_ALIAS.get(cls, []))
        fs = sum(f["counts"].get(a, 0) for a in FSD_ALIAS.get(cls, []))
        us_txt = f"{us} ({','.join(US8K_ALIAS[cls]) or '—'})" if us else "—"
        table.append((cls, e["counts"].get(cls, 0), us_txt, fs))
        print(f"{cls:16s} {e['counts'].get(cls, 0):7d} {us_txt:>16s} {fs:8d}")

    out = ROOT / "runs" / "dataset_stats.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"esc50": e, "us8k": u, "fsd50k": f, "real": r,
                               "snn10": table}, ensure_ascii=False, indent=2),
                   encoding="utf-8")

    md = ["# 数据集统计", "",
          "| 数据集 | 样本数 | 类别数 | 每类最少 | 每类最多 | 时长 |",
          "|---|---|---|---|---|---|"]
    md += [f"| {n} | {c_} | {c} | {lo} | {hi} | {dur} |" for n, c_, c, lo, hi, dur in rows]
    md += ["", "## SNN 用的 10 类在三个数据集里的数量", "",
           "| ESC-50 类 | ESC-50 | UrbanSound8K | FSD50K |", "|---|---|---|---|"]
    md += [f"| {a} | {b} | {c_} | {d} |" for a, b, c_, d in table]
    md += ["", "FSD50K 标签密度：" + "、".join(f"{k} 个标签 {v} 条"
                                          for k, v in f["labels_per_clip"].items()),
           "", "FSD50K 最多的 10 类：" + "、".join(f"{n}({c})" for n, c in
                                             Counter(f["counts"]).most_common(10))]
    (ROOT / "docs").mkdir(exist_ok=True)
    (ROOT / "docs" / "DATASET-STATS.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print(f"\n→ {out}\n→ {ROOT/'docs'/'DATASET-STATS.md'}")


if __name__ == "__main__":
    main()
