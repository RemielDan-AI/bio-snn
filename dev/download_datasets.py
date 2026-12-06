"""下载 FSD50K / UrbanSound8K（走 HF 镜像，支持断点续传）。

这两个数据集官方源在 Zenodo，本机连不上（http 000）；HF 镜像可用（约 1.6 MB/s）。
镜像里的数据是 parquet（音频以字节存在行里），下载后需要转成 wav。

用法：
  python dev/download_datasets.py --dataset urbansound8k
  python dev/download_datasets.py --dataset fsd50k
  python dev/download_datasets.py --dataset urbansound8k --list-only   # 只列分片
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

MIRROR = "https://hf-mirror.com"
DATASETS = {
    "urbansound8k": {"repo": "danavery/urbansound8K", "subdir": "data"},
    "fsd50k": {"repo": "nateraw/fsd50k", "subdir": "data"},
}
ROOT = Path(__file__).resolve().parent.parent


def list_files(repo: str, subdir: str) -> list[dict]:
    url = f"{MIRROR}/api/datasets/{repo}/tree/main/{subdir}"
    with urllib.request.urlopen(url, timeout=60) as r:
        return json.loads(r.read().decode("utf-8"))


def human(n: float) -> str:
    for unit in ("B", "KB", "MB", "GB"):
        if n < 1024:
            return f"{n:.1f}{unit}"
        n /= 1024
    return f"{n:.1f}TB"


def fetch(url: str, dest: Path) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and dest.stat().st_size > 0:
        print(f"  已存在，续传：{dest.name}")
    cmd = ["curl.exe", "-L", "-C", "-", "--retry", "5", "--retry-delay", "5",
           "-o", str(dest), url]
    subprocess.run(cmd, check=False)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True, choices=sorted(DATASETS))
    ap.add_argument("--out", default=None)
    ap.add_argument("--list-only", action="store_true", dest="list_only")
    args = ap.parse_args()

    spec = DATASETS[args.dataset]
    out = Path(args.out) if args.out else ROOT / "data" / args.dataset
    files = [f for f in list_files(spec["repo"], spec["subdir"]) if f["type"] == "file"]
    total = sum(f["size"] for f in files)
    print(f"{args.dataset}: {len(files)} 个分片，共 {human(total)} → {out}")

    if args.list_only:
        for f in files:
            print(f"  {f['path']}  {human(f['size'])}")
        return

    t0 = time.time()
    done = 0
    for i, f in enumerate(files, 1):
        dest = out / Path(f["path"]).name
        if dest.exists() and dest.stat().st_size == f["size"]:
            done += f["size"]
            continue
        t1 = time.time()
        fetch(f"{MIRROR}/datasets/{spec['repo']}/resolve/main/{f['path']}", dest)
        ok = dest.exists() and dest.stat().st_size == f["size"]
        done += dest.stat().st_size if dest.exists() else 0
        dt = max(time.time() - t1, 1e-6)
        print(f"  [{i}/{len(files)}] {dest.name}  "
              f"{'ok' if ok else '未完成'}  {human((dest.stat().st_size if dest.exists() else 0)/dt)}/s  "
              f"累计 {human(done)}/{human(total)}", flush=True)

    print(f"\n完成：{done}/{total} 用时 {human(time.time()-t0)}")
    if done < total:
        print("有分片未下完，重跑同一条命令会自动续传。")


if __name__ == "__main__":
    main()
