"""把下载好的 parquet 转成 wav + 标签清单（供 bio-snn 训练用）。

HF 镜像里的两个数据集都是 parquet，音频以字节存在行里；这里逐行写出 wav，
并生成 labels.jsonl（每行 {path, label, fold?}）。

用法：
  python dev/parquet_to_wav.py --dataset urbansound8k
  python dev/parquet_to_wav.py --dataset fsd50k --limit-per-class 200
"""
from __future__ import annotations

import argparse
import io
import json
from pathlib import Path

import pyarrow.parquet as pq
import soundfile as sf

ROOT = Path(__file__).resolve().parent.parent
DATASETS = {
    "urbansound8k": {"dir": ROOT / "data" / "urbansound8k", "out": ROOT / "data" / "us8k_wav"},
    "fsd50k": {"dir": ROOT / "data" / "fsd50k", "out": ROOT / "data" / "fsd50k_wav"},
}


def label_of(row: dict, dataset: str) -> str:
    for key in ("class", "label", "category", "labels", "class_name", "target"):
        v = row.get(key)
        if v is None:
            continue
        if isinstance(v, (list, tuple)) and v:
            return str(v[0])
        return str(v)
    return ""


def audio_bytes(row: dict):
    for key in ("audio", "bytes", "array"):
        v = row.get(key)
        if v is None:
            continue
        if isinstance(v, dict):              # datasets 的 Audio 结构
            v = v.get("bytes") or v.get("path")
        if isinstance(v, (bytes, bytearray)):
            return bytes(v)
    return None


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True, choices=sorted(DATASETS))
    ap.add_argument("--limit-per-class", type=int, default=0, dest="limit")
    ap.add_argument("--sr", type=int, default=8000)
    args = ap.parse_args()

    spec = DATASETS[args.dataset]
    shards = sorted(spec["dir"].glob("*.parquet"))
    if not shards:
        raise SystemExit(f"{spec['dir']} 里没有 parquet，先跑 dev/download_datasets.py")
    out = spec["out"]
    (out / "wav").mkdir(parents=True, exist_ok=True)
    manifest = out / "labels.jsonl"

    counts: dict[str, int] = {}
    n = 0
    with open(manifest, "w", encoding="utf-8") as mf:
        for shard in shards:
            t = pq.read_table(shard)
            cols = t.column_names
            print(f"{shard.name}: {t.num_rows} 行，列 {cols}")
            for i in range(t.num_rows):
                row = {c: t.column(c)[i].as_py() for c in cols}
                label = label_of(row, args.dataset)
                if args.limit and counts.get(label, 0) >= args.limit:
                    continue
                raw = audio_bytes(row)
                if raw is None:
                    continue
                try:
                    wav, sr = sf.read(io.BytesIO(raw), dtype="float32")
                except Exception:
                    continue
                if wav.ndim > 1:
                    wav = wav.mean(1)
                name = f"{Path(shard).stem[:12]}_{i:06d}.wav"
                sf.write(out / "wav" / name, wav, sr)
                rec = {"path": f"wav/{name}", "label": label, "orig_sr": sr,
                       "shard": shard.name}
                for key in ("fold", "classID", "slice_file_name", "start", "end"):
                    if key in row:
                        rec[key] = row[key]
                mf.write(json.dumps(rec, ensure_ascii=False) + "\n")
                counts[label] = counts.get(label, 0) + 1
                n += 1
            print(f"  累计 {n} 条，类别数 {len(counts)}", flush=True)

    (out / "classes.json").write_text(json.dumps(counts, ensure_ascii=False, indent=2),
                                      encoding="utf-8")
    print(f"\n共写出 {n} 条 → {out}\n清单 {manifest}\n类别分布 {out/'classes.json'}")


if __name__ == "__main__":
    main()
