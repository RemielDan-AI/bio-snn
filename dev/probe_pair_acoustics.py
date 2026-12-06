"""不依赖我们模型的独立检查：rain+thunder 配对片段，声学上更像哪一个？

之前的 86.6% 是用**我们自己训练的 rain/thunder 分类器**得出的，而那个分类器本身
对多标签片段未必可靠（循环论证）。这里改用**不学习的信号统计量**：

  low_ratio   ：20~200 Hz 能量占全带比例（雷声的低频轰鸣强）
  flatness    ：频谱平坦度（雨声更接近白噪声，平坦度高）
  impulsiveness：帧能量的 max/median（雷声是爆发式的）

把这些片段和 ESC-50 的纯净 rain / thunder 参考集比较距离，看离哪边更近。

用法：python dev/probe_pair_acoustics.py
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from scipy.io import wavfile
from scipy.signal import resample_poly

ROOT = Path(__file__).resolve().parent.parent
ESC = ROOT.parent / "audio-cnn" / "data" / "ESC-50-master"
POOL = ROOT / "data" / "pool"
SR = 8000


def load(path: Path) -> np.ndarray:
    fs, x = wavfile.read(path)
    x = x.astype(np.float32)
    if x.ndim > 1:
        x = x.mean(1)
    if fs != SR:
        g = np.gcd(SR, fs)
        x = resample_poly(x, SR // g, fs // g)
    return x / (np.abs(x).max() + 1e-9)


def features(x: np.ndarray, nfft: int = 512, hop: int = 256) -> np.ndarray:
    win = np.hanning(nfft)
    frames = [x[i:i + nfft] * win for i in range(0, max(1, len(x) - nfft), hop)]
    if not frames:
        frames = [np.pad(x, (0, nfft - len(x)))[:nfft] * win]
    spec = np.abs(np.fft.rfft(np.stack(frames), axis=1)) ** 2 + 1e-12
    freqs = np.fft.rfftfreq(nfft, 1 / SR)
    low = spec[:, freqs <= 200].sum() / spec.sum()
    flat = float(np.mean(np.exp(np.mean(np.log(spec), 1)) / (np.mean(spec, 1) + 1e-12)))
    e = spec.sum(1)
    imp = float(e.max() / (np.median(e) + 1e-12))
    return np.array([low, flat, np.log1p(imp)])


def main() -> None:
    import csv
    rows = list(csv.DictReader(open(ESC / "meta" / "esc50.csv", encoding="utf-8")))
    rain = [ESC / "audio" / r["filename"] for r in rows if r["category"] == "rain"]
    th = [ESC / "audio" / r["filename"] for r in rows if r["category"] == "thunderstorm"]

    def stats(paths):
        F = np.array([features(load(p)) for p in paths])
        return F.mean(0), F.std(0) + 1e-9

    ref_rain, sd_rain = stats(rain)
    ref_th, sd_th = stats(th)
    print(f"ESC rain 参考  low={ref_rain[0]:.3f} flat={ref_rain[1]:.3f} imp={np.expm1(ref_rain[2]):.1f}")
    print(f"ESC thunder 参考 low={ref_th[0]:.3f} flat={ref_th[1]:.3f} imp={np.expm1(ref_th[2]):.1f}")

    man = [json.loads(l) for l in
           (POOL / "manifest.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    seen, pairs = set(), []
    for r in man:
        if r["source"] != "fsd50k" or r["path"] in seen:
            continue
        seen.add(r["path"])
        if {"Rain", "Thunder"} <= set(r["orig_labels"]):
            pairs.append(r)
    print(f"\n配对片段 {len(pairs)} 条")

    closer_th = 0
    Fs = []
    for r in pairs:
        p = POOL / "fsd50k" / "rain" / Path(r["path"]).name
        if not p.exists():
            continue
        f = features(load(p))
        Fs.append(f)
        d_r = np.abs((f - ref_rain) / sd_rain).sum()
        d_t = np.abs((f - ref_th) / sd_th).sum()
        closer_th += int(d_t < d_r)
    Fs = np.array(Fs)
    print(f"按声学统计量判为「更像雷」的比例：{closer_th/len(Fs):.3f}（{closer_th}/{len(Fs)}）")
    print(f"配对片段均值   low={Fs[:,0].mean():.3f} flat={Fs[:,1].mean():.3f} "
          f"imp={np.expm1(Fs[:,2]).mean():.1f}")

    out = ROOT / "runs" / "pair_acoustics.json"
    out.write_text(json.dumps({"ref_rain": ref_rain.tolist(), "ref_thunder": ref_th.tolist(),
                               "n_pairs": int(len(Fs)),
                               "closer_to_thunder": closer_th / max(len(Fs), 1),
                               "pair_mean": Fs.mean(0).tolist()},
                              ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n→ {out}")


if __name__ == "__main__":
    main()
