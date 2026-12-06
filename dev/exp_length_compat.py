"""长度兼容性测试：输入不是 5 秒会怎样？

测四种长度：
  1 s、2.5 s、5 s（基准）、10 s（两段拼接）、20 s（四段拼接）
两种用法：
  (a) 直接送 predict()（当前行为）
  (b) 切成 5 秒块逐块预测再投票（应该的正确用法）

用法：python dev/exp_length_compat.py
"""
from __future__ import annotations

import csv
import sys
from collections import Counter
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "dev"))
from exp_fullband import load_wav_sr  # noqa: E402
from stream_predict_v19 import StreamPredictorV19  # noqa: E402

ESC = ROOT.parent / "audio-cnn" / "data" / "ESC-50-master"
SR = 8000


def concat(parts):
    return np.concatenate(parts)


def main() -> None:
    sp = StreamPredictorV19()
    rows = list(csv.DictReader(open(ESC / "meta" / "esc50.csv", encoding="utf-8")))
    by = {}
    for r in rows:
        by.setdefault(r["category"], []).append(ESC / "audio" / r["filename"])
    cats = ["dog", "rain", "clock_tick", "rooster"]
    W = {c: load_wav_sr(by[c][0], SR) for c in cats}

    print("=== (a) 直接送 predict() ===")
    print(f"{'长度':>8s}  " + "  ".join(f"{c:>14s}" for c in cats))
    for secs in (1.0, 2.5, 5.0, 10.0, 20.0):
        outs = []
        for c in cats:
            base = W[c]
            reps = int(np.ceil(secs / 5.0))
            w = np.tile(base, reps)[: int(secs * SR)]
            o = sp.predict(w)
            outs.append(f"{o['final'][:12]}({o['final_conf']:.2f})")
        print(f"{secs:8.1f}  " + "  ".join(f"{x:>14s}" for x in outs))

    print("\n=== (b) 切 5 秒块 + 投票 ===")
    print(f"{'长度':>8s}  " + "  ".join(f"{c:>14s}" for c in cats))
    for secs in (10.0, 20.0):
        outs = []
        for c in cats:
            w = np.tile(W[c], int(np.ceil(secs / 5.0)))[: int(secs * SR)]
            chunks = [w[i:i + 5 * SR] for i in range(0, len(w) - 5 * SR + 1, 5 * SR)]
            votes = []
            for ch in chunks:
                o = sp.predict(ch)
                votes.append(o["final"])
            cnt = Counter(votes)
            top, n = cnt.most_common(1)[0]
            outs.append(f"{top[:12]}({n}/{len(chunks)})")
        print(f"{secs:8.1f}  " + "  ".join(f"{x:>14s}" for x in outs))

    print("\n=== 短于 5 秒时的填充影响 ===")
    for secs in (0.5, 1.0, 2.5, 4.0):
        row = []
        for c in cats:
            w = W[c][: int(secs * SR)]
            o = sp.predict(w)
            row.append(f"{o['final'][:10]}({o['final_conf']:.2f})")
        print(f"{secs:8.1f}  " + "  ".join(f"{x:>14s}" for x in row))


if __name__ == "__main__":
    main()
