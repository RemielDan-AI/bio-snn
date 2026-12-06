"""扫「像大风」的片段：按低频占比排序，找出可以直接拿来当 wind 样本的块。

为什么要这么筛：现有 8 段真实录音的低频占比都 <41%，
而「呼呼大风」应该是低频（50–400 Hz）主导。这里逐 5 秒块算低频占比，
把最高的几块列出来，方便人工试听确认。

用法：
  python dev/scan_wind_chunks.py                     # 扫 data 下所有 *_8k.wav
  python dev/scan_wind_chunks.py --file data/x.wav   # 只扫一个
  python dev/scan_wind_chunks.py --top 10            # 每段列前 10 块
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.io import wavfile
from scipy.signal import butter, filtfilt

ROOT = Path(__file__).resolve().parent.parent
SR = 8000


def load(p):
    fs, x = wavfile.read(p)
    x = x.astype(np.float32)
    if x.ndim > 1:
        x = x.mean(1)
    if x.dtype.kind in "iu":
        x = x / (np.iinfo(x.dtype).max + 1e-9)
    return x


def band_share(c):
    c = c / (np.abs(c).max() + 1e-9)
    e = []
    for lo, hi in ((50, 400), (400, 1500), (1600, 3200)):
        b, a = butter(2, [max(20, lo) / (SR / 2), min(hi, SR / 2 - 1) / (SR / 2)], btype="band")
        e.append((filtfilt(b, a, c) ** 2).mean())
    e = np.array(e) + 1e-12
    return e / e.sum()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--file")
    ap.add_argument("--top", type=int, default=6)
    ap.add_argument("--thr", type=float, default=0.45, help="低频占比阈值（默认 0.45）")
    a = ap.parse_args()

    files = [Path(a.file)] if a.file else sorted((ROOT / "data").glob("*_8k.wav"))
    out = {}
    print(f"{'文件':22s}{'块数':>6s}{'低频中位':>9s}{'低频最大':>9s}{'过阈块':>8s}")
    for p in files:
        if not p.exists():
            continue
        x = load(p)
        m = 5 * SR
        n = len(x) // m
        if n == 0:
            continue
        shares = []
        for i in range(n):
            c = x[i * m:(i + 1) * m]
            shares.append(band_share(c)[0])
        shares = np.array(shares)
        top_idx = np.argsort(-shares)[: a.top]
        over = int((shares >= a.thr).sum())
        out[p.name] = {"n_chunks": int(n), "low_median": round(float(np.median(shares)), 3),
                       "low_max": round(float(shares.max()), 3), "over_thr": over,
                       "top": [{"chunk": int(i), "start_sec": round(i * 5.0, 1),
                                "low_share": round(float(shares[i]), 3)} for i in top_idx]}
        print(f"{p.name:22s}{n:6d}{np.median(shares):9.1%}{shares.max():9.1%}{over:8d}")

    print(f"\n阈值 {a.thr:.0%}：低频占比超过它的块才算「风主导」，可拿去当 wind 样本")
    for name, d in out.items():
        if d["top"]:
            t = d["top"][0]
            print(f"  {name:22s} 最强块 #{t['chunk']}（{t['start_sec']}s 起）低频 {t['low_share']:.1%}")
    (ROOT / "runs" / "wind_scan.json").write_text(
        json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print("\n→ runs/wind_scan.json")


if __name__ == "__main__":
    main()
