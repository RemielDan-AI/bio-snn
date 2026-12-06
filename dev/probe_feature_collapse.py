"""量化特征空间的「塌缩」程度：不同类别的特征有多像。

指标：
  同类余弦 / 异类余弦    —— 若异类也接近 1，说明特征几乎不带类别信息
  between/within 散度比   —— trace(S_between) / trace(S_within)
  前 10 主成分解释方差比    —— 越低说明信息越分散在高维噪声里

用法：python dev/probe_feature_collapse.py
"""
from __future__ import annotations

import json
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


def main() -> None:
    import csv
    rows = list(csv.DictReader(open(ESC / "meta" / "esc50.csv", encoding="utf-8")))
    esc = {c: [ESC / "audio" / r["filename"] for r in rows if r["category"] == c]
           for c in CLASSES}
    ns = load_snn(ESC)
    Net, temporal = ns["Net"], load_temporal(ESC)["temporal_feats"]
    net = Net(n_frames=40, tau_m=20.0, seed=1)
    F, y = [], []
    for i, c in enumerate(CLASSES):
        for p in esc[c]:
            w = load_wav(p)
            F.append(np.concatenate([net.run(w), temporal(w, n_frames=40)]))
            y.append(i)
    F, y = np.array(F), np.array(y)

    N = F / (np.linalg.norm(F, axis=1, keepdims=True) + 1e-9)
    C = N @ N.T
    same = C[np.equal.outer(y, y) & ~np.eye(len(y), dtype=bool)]
    diff = C[~np.equal.outer(y, y)]
    print(f"同类余弦 {same.mean():.4f}   异类余弦 {diff.mean():.4f}")

    # 散度
    Fc = F - F.mean(0)
    Sb = np.zeros((F.shape[1], F.shape[1]))
    Sw = np.zeros_like(Sb)
    for c in range(len(CLASSES)):
        m = F[y == c]
        mc = m.mean(0)
        Sb += len(m) * np.outer(mc - F.mean(0), mc - F.mean(0))
        d = m - mc
        Sw += d.T @ d
    print(f"between/within 散度比 {np.trace(Sb) / (np.trace(Sw) + 1e-9):.4f}")

    Fc_n = Fc / (np.linalg.norm(Fc, axis=1, keepdims=True) + 1e-9)
    s = np.linalg.svd(Fc_n, compute_uv=False) ** 2
    ev = s / s.sum()
    print(f"前 10 主成分解释方差 {ev[:10].sum():.3f}   第 1 主成分 {ev[0]:.3f}")
    print(f"总维数 {F.shape[1]}")

    out = ROOT / "runs" / "feature_collapse.json"
    out.write_text(json.dumps({"same_cos": float(same.mean()), "diff_cos": float(diff.mean()),
                               "between_within": float(np.trace(Sb) / (np.trace(Sw) + 1e-9)),
                               "pc10_var": float(ev[:10].sum()), "pc1_var": float(ev[0]),
                               "dim": int(F.shape[1])}, ensure_ascii=False, indent=2),
                   encoding="utf-8")
    print(f"\n→ {out}")


if __name__ == "__main__":
    main()
