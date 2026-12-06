"""建立统一样本池：把各数据集按类别归到一个目录，并统计每类数量。

目录结构：
  data/pool/esc50/<class>/*.wav      （硬链接，不占额外空间）
  data/pool/us8k/<class>/*.wav       （硬链接）
  data/pool/real/<class>/*.wav       （硬链接，snn-audio 的 6 条录音切窗）
  data/pool/fsd50k/<label>/*.wav     （从 parquet 抽出来，只收「单标签」样本）
  data/pool/manifest.jsonl

用法：
  python dev/build_pool.py --sources fsd50k            # 只抽 FSD50K 单标签
  python dev/build_pool.py --sources all               # 四边都建
  python dev/build_pool.py --stats-only                # 只统计
"""
from __future__ import annotations

import argparse
import io
import json
import os
import re
from collections import Counter, defaultdict
from pathlib import Path

import pyarrow.parquet as pq
import soundfile as sf

ROOT = Path(__file__).resolve().parent.parent
AUDIO = ROOT.parent / "audio-cnn"
ESC = AUDIO / "data" / "ESC-50-master"
US8K = ROOT / "data" / "us8k_wav"
FSD = ROOT / "data" / "fsd50k"
REAL = ROOT / "data" / "data"
POOL = ROOT / "data" / "pool"

# ESC-50 名 → FSD50K 标签
FSD2ESC = {
    "Dog": "dog", "Rain": "rain", "Raindrop": "rain",
    "Waves_and_surf": "sea_waves", "Ocean": "sea_waves",
    "Crying_and_sobbing": "crying_baby",
    "Clock": "clock_tick", "Tick": "clock_tick", "Tick-tock": "clock_tick",
    "Sneeze": "sneezing",
    "Chicken_and_rooster": "rooster", "Crow": "rooster",
    "Crackle": "crackling_fire", "Fire": "crackling_fire",
    "Chirp_and_tweet": "chirping_birds",
    "Bird_vocalization_and_bird_call_and_bird_song": "chirping_birds",
    "Thunder": "thunderstorm", "Thunderstorm": "thunderstorm",
    "Siren": "siren", "Car_horn_and_car_alarm": "car_horn", "Vehicle_horn_and_car_horn_and_honking": "car_horn",
    "Wind": "wind", "Water": "water_drops", "Pouring_water": "pouring_water",
    "Laughter": "laughing", "Cough": "coughing", "Sneeze_2": "sneezing",
    "Footsteps": "footsteps", "Clapping": "clapping", "Church_bell": "church_bells",
    "Crackling_fire": "crackling_fire",
}
US8K2ESC = {"dog_bark": "dog", "siren": "siren", "car_horn": "car_horn"}
REAL2ESC = {"rain": "rain", "wave": "sea_waves", "clock_fast": "clock_tick",
            "clock_slow": "clock_tick", "birds": "chirping_birds", "crackle": "crackling_fire"}
ESC_CLASSES = [r["category"] for r in
               __import__("csv").DictReader(open(ESC / "meta" / "esc50.csv", encoding="utf-8"))]


def safe(name: str, limit: int = 60) -> str:
    """去掉 Windows 非法文件名字符（FSD50K 的 title 里会出现 * 之类）。"""
    return re.sub(r'[<>:"/\\|?*\x00-\x1f]', "_", str(name))[:limit]


def link(src: Path, dst: Path) -> bool:
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists():
        return True
    try:
        os.link(src, dst)
        return True
    except OSError:
        import shutil
        shutil.copy2(src, dst)
        return True


def build_fsd50k(manifest) -> Counter:
    """只抽「含目标类」的片段（允许一条多标签），按归并后的 ESC 类名分目录。

    为什么不能只收单标签：FSD50K 的单标签样本集中在 Fart/Tools/Human_voice 这类上位类，
    真正要的 dog/rain/thunderstorm 几乎都是多标签（实测 dog 单标签 0 条、thunderstorm 7 条）。
    所以这里按「包含该标签」抽取，并记录 n_labels 供训练时按纯度筛选。
    """
    counts = Counter()
    shards = sorted(FSD.glob("*.parquet"))
    total_rows = 0
    for sh in shards:
        t = pq.read_table(sh, columns=["labels", "title", "audio", "split"])
        for labels, title, audio, split in zip(t.column("labels").to_pylist(),
                                               t.column("title").to_pylist(),
                                               t.column("audio").to_pylist(),
                                               t.column("split").to_pylist()):
            total_rows += 1
            if not labels:
                continue
            parts = [p.strip() for p in str(labels).split(",") if p.strip()]
            targets = sorted({FSD2ESC[p] for p in parts if p in FSD2ESC})
            if not targets:
                continue
            raw = (audio or {}).get("bytes")
            if raw is None:
                continue
            try:
                wav, sr = sf.read(io.BytesIO(raw), dtype="float32")
            except Exception:
                continue
            if wav.ndim > 1:
                wav = wav.mean(1)
            base = f"{safe(title or 'x', 40).replace(' ', '_')}__{total_rows}"
            for canon in targets:
                dst = POOL / "fsd50k" / safe(canon) / f"{base}.wav"
                dst.parent.mkdir(parents=True, exist_ok=True)
                sf.write(dst, wav, sr)
                manifest.append({"path": str(dst.relative_to(POOL)), "source": "fsd50k",
                                 "class": canon, "orig_labels": parts,
                                 "n_labels": len(parts), "split": split})
                counts[canon] += 1
        print(f"  {sh.name}: 累计 {sum(counts.values())} 条（目标类）", flush=True)
    print(f"FSD50K 共扫描 {total_rows} 条，抽到目标类 {sum(counts.values())} 条，"
          f"{len(counts)} 个类")
    return counts


def build_links(source: str, files: list[tuple[Path, str]], manifest) -> Counter:
    counts = Counter()
    for src, cls in files:
        dst = POOL / source / cls / src.name
        link(src, dst)
        manifest.append({"path": str(dst.relative_to(POOL)), "source": source, "class": cls})
        counts[cls] += 1
    return counts


def esc_items():
    return [(ESC / "audio" / r["filename"], r["category"])
            for r in __import__("csv").DictReader(open(ESC / "meta" / "esc50.csv", encoding="utf-8"))]


def us8k_items():
    rows = [json.loads(l) for l in (US8K / "labels.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    return [(US8K / r["path"], r["label"]) for r in rows]


def real_items():
    return [(p, REAL2ESC.get(p.stem, p.stem)) for p in sorted(REAL.glob("*.wav"))]


def canon_of(src: str, cls: str) -> str | None:
    if src == "fsd50k":
        # 抽取时已经写成 ESC 类名；兼容原始标签名两种情况
        return cls if cls in ESC_CLASSES else FSD2ESC.get(cls)
    if src == "us8k":
        return US8K2ESC.get(cls)
    return cls


def stats(manifest) -> None:
    per_source_canon = defaultdict(Counter)
    per_source_raw = defaultdict(Counter)
    merged = Counter()
    unmapped = defaultdict(Counter)
    for r in manifest:
        cls, src = r["class"], r["source"]
        per_source_raw[src][cls] += 1
        canon = canon_of(src, cls)
        if canon:
            per_source_canon[src][canon] += 1
            merged[canon] += 1
        else:
            unmapped[src][cls] += 1

    print("\n== 各来源数量 ==")
    for src, c_ in per_source_raw.items():
        print(f"  {src:8s} {sum(c_.values()):6d} 条 / {len(c_)} 类")
    print(f"  {'合计':8s} {sum(sum(c_.values()) for c_ in per_source_raw.values()):6d} 条")

    srcs = list(per_source_raw)
    print("\n== 合并后（按 ESC-50 类名归并，全部）==")
    print(f"{'类':16s} " + " ".join(f"{s:>8s}" for s in srcs) + f" {'合计':>7s}")
    for cls, total in merged.most_common():
        parts = " ".join(f"{per_source_canon[s].get(cls, 0):8d}" for s in srcs)
        print(f"{cls:16s} {parts} {total:7d}")

    for s, c_ in unmapped.items():
        print(f"\n== 未归并到 ESC-50 的 {s} 类（{len(c_)} 个，共 {sum(c_.values())} 条）前 10 ==")
        print("  " + "、".join(f"{k}({v})" for k, v in c_.most_common(10)))

    out = ROOT / "runs" / "pool_stats.json"
    out.write_text(json.dumps(
        {"per_source_canon": {k: dict(v) for k, v in per_source_canon.items()},
         "per_source_raw": {k: dict(v) for k, v in per_source_raw.items()},
         "merged": dict(merged),
         "unmapped": {k: dict(v) for k, v in unmapped.items()}},
        ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n→ {out}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--sources", default="fsd50k", help="all 或逗号分隔：esc50,us8k,real,fsd50k")
    ap.add_argument("--stats-only", action="store_true", dest="stats_only")
    args = ap.parse_args()
    srcs = ["fsd50k"] if args.sources == "all" else [s.strip() for s in args.sources.split(",")]
    if args.sources == "all":
        srcs = ["esc50", "us8k", "real", "fsd50k"]

    manifest_path = POOL / "manifest.jsonl"
    manifest: list[dict] = []
    if manifest_path.exists():
        manifest = [json.loads(l) for l in manifest_path.read_text(encoding="utf-8").splitlines() if l.strip()]

    if not args.stats_only:
        if "esc50" in srcs:
            c = build_links("esc50", esc_items(), manifest)
            print(f"ESC-50 链接 {sum(c.values())} 条 / {len(c)} 类")
        if "us8k" in srcs:
            c = build_links("us8k", us8k_items(), manifest)
            print(f"US8K 链接 {sum(c.values())} 条 / {len(c)} 类")
        if "real" in srcs:
            c = build_links("real", real_items(), manifest)
            print(f"真实录音 {sum(c.values())} 条 / {len(c)} 类")
        if "fsd50k" in srcs:
            build_fsd50k(manifest)
        manifest_path.parent.mkdir(parents=True, exist_ok=True)
        manifest_path.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in manifest),
                                 encoding="utf-8")
        print(f"→ {manifest_path}（{len(manifest)} 条）")

    stats(manifest)


if __name__ == "__main__":
    main()
