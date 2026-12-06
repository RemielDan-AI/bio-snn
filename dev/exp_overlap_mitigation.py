"""跨切点声音的缓解测试：重叠切块 vs 硬切。

构造一个「狗叫正好落在 5 秒切点上」的 10 秒音频：
  底噪 = rain（10 秒）
  叠加 = dog 的一段 0.9 秒，放在 4.55–5.45 秒（横跨切点）

对比三种切法：
  A 硬切 hop=5.0    块：0–5、5–10
  B 半重叠 hop=2.5  块：0–5、2.5–7.5、5–10
  C 四分之一重叠 hop=1.25

指标：能否报出 dog（并且不把 rain 弄丢）。

用法：python dev/exp_overlap_mitigation.py
"""
from __future__ import annotations

import csv
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "dev"))
from exp_fullband import load_wav_sr  # noqa: E402
from stream_predict_v19 import StreamPredictorV19  # noqa: E402

ESC = ROOT.parent / "audio-cnn" / "data" / "ESC-50-master"
SR = 8000


def load(cat):
    rows = list(csv.DictReader(open(ESC / "meta" / "esc50.csv", encoding="utf-8")))
    r = next(x for x in rows if x["category"] == cat)
    return load_wav_sr(ESC / "audio" / r["filename"], SR)


def overlay(base, event, at_sec, gain=1.0):
    out = base.copy()
    s = int(at_sec * SR)
    n = min(len(event), len(out) - s)
    out[s:s + n] += gain * event[:n]
    return out


def aggregate(chunks, thr=0.30):
    """重叠块的聚合：每类取最大置信度。"""
    best = defaultdict(float)
    for c in chunks:
        if c["rejected"]:
            continue
        best[c["final"]] = max(best[c["final"]], c["final_conf"])
    return sorted([(k, round(v, 3)) for k, v in best.items() if v >= thr],
                  key=lambda x: -x[1])


def main() -> None:
    sp = StreamPredictorV19()
    rain = np.tile(load("rain"), 2)      # 拼成 10 秒
    dog = load("dog")

    # 找狗叫最有代表性的 0.9 秒（能量最高处）
    win = int(0.9 * SR)
    e = np.array([np.abs(dog[i:i + win]).mean() for i in range(0, len(dog) - win, SR // 4)])
    s = int(np.argmax(e)) * (SR // 4)
    dog_seg = dog[s:s + win]
    dog_seg = dog_seg / (np.abs(dog_seg).max() + 1e-9) * 0.5

    print(f"构造：rain 10 秒 + dog 0.9 秒 放在 4.55–5.45 秒")
    x = overlay(rain, dog_seg, 4.55, gain=1.0)

    for hop in (5.0, 2.5, 1.25):
        r = sp.predict_long(x, chunk_sec=5.0, hop_sec=hop)
        names = [(c["start"], c["final"], c["final_conf"], c["rejected"]) for c in r["chunks"]]
        agg = aggregate(r["chunks"])
        print(f"\nhop={hop:.2f}  {r['n_chunks']} 块")
        for st, f, cf, rj in names:
            print(f"   {st:5.2f}s → {f:14s} {cf:.2f} {'(拒)' if rj else ''}")
        print(f"   聚合：{agg}")
        print(f"   报出 dog: {any(k == 'dog' for k, _ in agg)}   报出 rain: {any(k == 'rain' for k, _ in agg)}")


if __name__ == "__main__":
    main()
