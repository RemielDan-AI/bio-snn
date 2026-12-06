"""打印系统的真实输出格式：单源（50 类打分表）与混合（候选集合）。

用法：python dev/demo_output_format.py
"""
from __future__ import annotations

import csv
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "dev"))
from exp_fullband import load_wav_sr  # noqa: E402
from exp_mel_cnn import mel_filterbank, mel_spec  # noqa: E402
from exp_mixture_mel import mix_two  # noqa: E402
from stream_predict_v19 import StreamPredictorV19  # noqa: E402
from mixture_predict import MixturePredictor  # noqa: E402

ESC = ROOT.parent / "audio-cnn" / "data" / "ESC-50-master"


def load_row(cat):
    rows = list(csv.DictReader(open(ESC / "meta" / "esc50.csv", encoding="utf-8")))
    r = next(x for x in rows if x["category"] == cat)
    return ESC / "audio" / r["filename"]


def main() -> None:
    sp = StreamPredictorV19()
    mp = MixturePredictor()
    fb = mel_filterbank()

    for cat in ("dog", "rain", "clock_tick"):
        wav = load_wav_sr(load_row(cat), 8000)
        mel = mel_spec(wav, fb)
        T = sp.config["frames"]
        if mel.shape[1] < T:
            mel = np.pad(mel, ((0, 0), (0, T - mel.shape[1])))
        mel = mel[:, :T]
        counts, env12 = sp._snn(wav)

        rows = []
        for key, name in (("A", "前2.5s"), ("C", "后2.5s"), ("B", "全5s")):
            m, norm, (a, b) = sp.models[key]
            seg = mel[:, a:b][None, None, :, :]
            e = torch.tensor((seg - norm["mu"]) / (norm["sd"] + 1e-6), dtype=torch.float32)
            sm = np.array(norm["sm"], dtype=np.float32)
            ss = np.array(norm["ss"], dtype=np.float32)
            fa, fbb = (0, 20) if key == "A" else ((20, 40) if key == "C" else (0, 40))
            xs = sp._xs(counts, env12, fa, fbb)
            x = torch.tensor(((xs - sm) / (ss + 1e-6))[None, :], dtype=torch.float32)
            with torch.no_grad():
                p = torch.softmax(m(e, x), 1).numpy()[0]
            rows.append((name, p))

        print("=" * 74)
        print(f"【单源】真实类别 = {cat}")
        print(f"{'排名':<4}{'类别':<20}{'前2.5s':>10}{'后2.5s':>10}{'全5s':>10}")
        order = np.argsort(-rows[2][1])
        for r, idx in enumerate(order[:5], 1):
            print(f"{r:<4}{sp.classes[idx]:<20}{rows[0][1][idx]:>10.3f}"
                  f"{rows[1][1][idx]:>10.3f}{rows[2][1][idx]:>10.3f}")
        out = sp.predict(wav)
        print(f"→ 输出：first={out['first']}({out['first_conf']})  "
              f"final={out['final']}  confirmed={out['confirmed']}  support={out['support']}")

    print("=" * 74)
    pairs = [("dog", "rain"), ("clock_tick", "sea_waves"), ("rooster", "crackling_fire")]
    for a, b in pairs:
        mix = mix_two(load_wav_sr(load_row(a), 8000), load_wav_sr(load_row(b), 8000))
        p = mp.scores(mix)
        order = np.argsort(-p)[:6]
        print(f"【混合】{a} + {b}")
        for idx in order:
            print(f"    {mp.classes[idx]:<20}{p[idx]:>8.3f}")
        out = mp.predict(mix, rel=0.8)
        print(f"→ 输出 classes={out['classes']}  (共 {out['set_size']} 个)")


if __name__ == "__main__":
    main()
