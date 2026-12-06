"""特征层面看：两个声音相加后，SNN 特征变成什么样？

三个量：
  cos_a / cos_b   混合特征与两个父样本特征的余弦相似度
  nearest         混合特征「更像哪一个父样本」的比例（应接近 0.5 才算能同时表达）
  blend_ratio     ||F_mix - (Fa+Fb)/2|| / ||Fa - Fb||（越小越像「两者的中点」）

用法：python dev/probe_mixture_features.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "dev"))
from run_eval import load_snn, load_temporal  # noqa: E402

from scipy.io import wavfile                   # noqa: E402
from scipy.signal import resample_poly         # noqa: E402

ESC = ROOT.parent / "audio-cnn" / "data" / "ESC-50-master"
SR = 8000
CLASSES = ["dog", "rain", "sea_waves", "crying_baby", "clock_tick",
           "sneezing", "rooster", "crackling_fire", "chirping_birds", "thunderstorm"]


def load_wav(p: Path) -> np.ndarray:
    fs, x = wavfile.read(p)
    x = x.astype(np.float32)
    if x.ndim > 1:
        x = x.mean(1)
    if fs != SR:
        g = np.gcd(SR, fs)
        x = resample_poly(x, SR // g, fs // g)
    return x / (np.abs(x).max() + 1e-9)


def mix(wavs):
    n = max(len(w) for w in wavs)
    out = np.zeros(n, dtype=np.float32)
    for w in wavs:
        w = w[:n]
        out[: len(w)] += w / (np.sqrt(np.mean(w ** 2)) + 1e-9)
    return out / (np.abs(out).max() + 1e-9)


def main() -> None:
    import csv
    rows = list(csv.DictReader(open(ESC / "meta" / "esc50.csv", encoding="utf-8")))
    esc = {c: [ESC / "audio" / r["filename"] for r in rows if r["category"] == c]
           for c in CLASSES}
    ns = load_snn(ESC)
    Net, temporal = ns["Net"], load_temporal(ESC)["temporal_feats"]
    net = Net(n_frames=40, tau_m=20.0, seed=1)

    def feats(w):
        return np.concatenate([net.run(w), temporal(w, n_frames=40)])

    rng = np.random.default_rng(0)
    cos_a, cos_b, nearest, blend = [], [], [], []
    for _ in range(60):
        ca, cb = rng.choice(len(CLASSES), 2, replace=False)
        wa = load_wav(esc[CLASSES[ca]][rng.integers(40)])
        wb = load_wav(esc[CLASSES[cb]][rng.integers(40)])
        fa, fb, fm = feats(wa), feats(wb), feats(mix([wa, wb]))
        na, nb, nm = (f / (np.linalg.norm(f) + 1e-9) for f in (fa, fb, fm))
        sa, sb = float(nm @ na), float(nm @ nb)
        cos_a.append(sa)
        cos_b.append(sb)
        nearest.append(sa > sb)
        blend.append(float(np.linalg.norm(fm - (fa + fb) / 2) / (np.linalg.norm(fa - fb) + 1e-9)))

    print(f"cos(混合, A) 均值 {np.mean(cos_a):.3f}")
    print(f"cos(混合, B) 均值 {np.mean(cos_b):.3f}")
    print(f"混合更像 A 的比例 {np.mean(nearest):.3f}（0.5 = 无偏，>0.5 说明偏向一个）")
    print(f"blend_ratio {np.mean(blend):.3f}（<0.5 像中点，>1 说明远离两者）")
    print(f"耦合强度：|cosA - cosB| 均值 {np.mean(np.abs(np.array(cos_a) - np.array(cos_b))):.3f}")

    out = ROOT / "runs" / "mixture_features.json"
    out.write_text(__import__("json").dumps(
        {"cos_a": float(np.mean(cos_a)), "cos_b": float(np.mean(cos_b)),
         "nearest_a": float(np.mean(nearest)), "blend_ratio": float(np.mean(blend)),
         "abs_diff": float(np.mean(np.abs(np.array(cos_a) - np.array(cos_b))))},
        ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n→ {out}")


if __name__ == "__main__":
    main()
