"""分析 6 段真实录音的声学特征，看「呼呼大风」和「沙沙声」能否用简单指标分开。

对每段音频取若干 5 秒块，算 8 个指标：
  level_db     RMS 电平（dB）
  low_ratio    80–400 Hz 能量占比（呼呼大风的标志）
  mid_ratio    400–1500 Hz 占比
  high_ratio   1500–3800 Hz 占比（沙沙声/水声的标志）
  centroid     频谱重心（Hz）
  flatness     谱平坦度
  mod_depth    包络慢调制深度
  crest        峰值因子

输出：每段的指标中位数 + 两两距离（判断哪几段属于同一类）。

用法：python dev/analyze_wind_sources.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "dev"))
from scipy.io import wavfile  # noqa: E402
from scipy.signal import butter, filtfilt  # noqa: E402

SR = 8000
SOURCES = {
    "沸腾": "boiling_8k.wav",
    "麦田1": "wheat_8k.wav",
    "麦田2": "wheat2_8k.wav",
    "树叶": "leaves_8k.wav",
    "竹林": "bamboo_8k.wav",
    "芦苇水": "reeds_8k.wav",
}


def load(path):
    fs, x = wavfile.read(path)
    x = x.astype(np.float32)
    if x.ndim > 1:
        x = x.mean(1)
    if x.dtype.kind in "iu":
        x = x / (np.iinfo(x.dtype).max + 1e-9)
    return x


def band_energy(x, lo, hi):
    lo_n, hi_n = max(20.0, lo) / (SR / 2), min(SR / 2 - 1, hi) / (SR / 2)
    if lo_n >= hi_n:
        return 0.0
    b, a = butter(2, [lo_n, hi_n], btype="band")
    y = filtfilt(b, a, x)
    return float((y ** 2).mean())


def feats(chunk):
    x = chunk / (np.abs(chunk).max() + 1e-9)
    tot = float((x ** 2).mean()) + 1e-12
    low = band_energy(x, 80, 400)
    mid = band_energy(x, 400, 1500)
    high = band_energy(x, 1500, 3800)
    spec = np.abs(np.fft.rfft(x * np.hanning(len(x)))) ** 2 + 1e-12
    f = np.fft.rfftfreq(len(x), 1 / SR)
    centroid = float((spec * f).sum() / spec.sum())
    flat = float(np.exp(np.mean(np.log(spec))) / np.mean(spec))
    hop = int(0.01 * SR)
    n = len(x) // hop
    env = np.array([np.abs(x[i * hop:(i + 1) * hop]).mean() for i in range(n)]) + 1e-9
    env = env / env.mean()
    k = max(1, int(0.5 / 0.01))
    slow = np.convolve(env, np.ones(k) / k, mode="same")
    mod = float(slow.std() / (slow.mean() + 1e-9))
    crest = float(np.abs(x).max() / (np.sqrt(tot) + 1e-9))
    return dict(level_db=round(10 * np.log10(tot + 1e-12), 1),
                low_ratio=round(low / (low + mid + high + 1e-12), 3),
                mid_ratio=round(mid / (low + mid + high + 1e-12), 3),
                high_ratio=round(high / (low + mid + high + 1e-12), 3),
                centroid=round(centroid, 0), flatness=round(flat, 3),
                mod_depth=round(mod, 3), crest=round(crest, 1))


def main() -> None:
    out = {}
    for name, fn in SOURCES.items():
        p = ROOT / "data" / fn
        if not p.exists():
            print(f"缺少 {fn}")
            continue
        x = load(p)
        m = int(5.0 * SR)
        n = len(x) // m
        step = max(1, n // 120)          # 每段最多 120 个块
        chunks = [x[i * m:(i + 1) * m] for i in range(0, n, step)][:120]
        F = [feats(c) for c in chunks]
        med = {k: round(float(np.median([d[k] for d in F])), 3) for k in F[0]}
        out[name] = {"file": fn, "dur_sec": round(len(x) / SR, 1),
                     "n_chunks": len(chunks), "median": med,
                     "iqr_low_ratio": round(float(np.percentile([d["low_ratio"] for d in F], 75)
                                                  - np.percentile([d["low_ratio"] for d in F], 25)), 3)}
        print(f"{name:6s} {len(x)/SR:6.0f}s  level {med['level_db']:6.1f}dB  "
              f"低{med['low_ratio']:.2f} 中{med['mid_ratio']:.2f} 高{med['high_ratio']:.2f}  "
              f"重心 {med['centroid']:5.0f}Hz  平坦 {med['flatness']:.3f}  "
              f"调制 {med['mod_depth']:.2f}  峰值因子 {med['crest']:.1f}")

    # 两两距离（用中位数向量，标准化后欧氏）
    keys = list(out)
    vecs = {}
    for k in keys:
        m = out[k]["median"]
        vecs[k] = np.array([m["low_ratio"], m["high_ratio"], m["centroid"] / 2000,
                            m["flatness"], m["mod_depth"]])
    print("\n两两距离（越小越像）：")
    print("       " + "".join(f"{k:>8s}" for k in keys))
    for a in keys:
        row = "".join(f"{np.linalg.norm(vecs[a]-vecs[b]):8.3f}" for b in keys)
        print(f"{a:>6s} {row}")

    (ROOT / "runs" / "wind_sources.json").write_text(
        json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print("\n→ runs/wind_sources.json")


if __name__ == "__main__":
    main()
