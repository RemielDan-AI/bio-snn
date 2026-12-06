"""混合任务推理接口（v20）：难类过采样后的多标签模型。

    from mixture_predict import MixturePredictor
    mp = MixturePredictor()                 # models/mixture-v20.pt
    mp.predict(wav)                         # 默认 rel=0.90
    mp.predict(wav, rel=0.8)                # 更宽（多召回）

官方 5 折：rel=0.8 → 全对 0.207、至少一个 0.827、F1 0.441、平均报 2.69
难类（逐类召回最差 15 类）召回 0.506（v18 是 0.368）
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "dev"))
from exp_dual_channel import CNN2  # noqa: E402
from exp_power_features import band_power  # noqa: E402


def mix_two(a, b):
    n = min(len(a), len(b))
    return a[:n] / (np.sqrt((a[:n] ** 2).mean()) + 1e-9) + \
        b[:n] / (np.sqrt((b[:n] ** 2).mean()) + 1e-9)


class MixturePredictor:
    def __init__(self, ckpt: Path | None = None):
        ckpt = ckpt or (ROOT / "models" / "mixture-v20.pt")
        d = torch.load(ckpt, map_location="cpu", weights_only=False)
        self.classes = d["classes"]
        self.norm = d["norm"]
        self.config = d.get("config", {})
        self.hard_classes = d.get("hard_classes", [])
        nC = len(self.classes)
        self.m = CNN2(nC, 2)
        self.m.load_state_dict(d["state_dict"])
        self.m.eval()

    def scores(self, wav: np.ndarray) -> np.ndarray:
        a = band_power(wav, "amp")
        r = band_power(wav, "rms")
        x = np.stack([(a - self.norm["am"]) / (self.norm["asd"] + 1e-6),
                      (r - self.norm["rm"]) / (self.norm["rsd"] + 1e-6)])[None]
        t = torch.tensor(x, dtype=torch.float32).permute(0, 1, 3, 2)
        with torch.no_grad():
            return torch.sigmoid(self.m(t)).numpy()[0]

    def predict(self, wav: np.ndarray, rel: float = 0.90) -> dict:
        p = self.scores(wav)
        keep = np.where(p >= rel * p.max())[0]
        order = keep[np.argsort(-p[keep])]
        return {"classes": [self.classes[i] for i in order],
                "scores": {self.classes[i]: round(float(p[i]), 3) for i in order},
                "set_size": int(len(order))}


if __name__ == "__main__":
    import csv
    ESC = ROOT.parent / "audio-cnn" / "data" / "ESC-50-master"
    from exp_fullband import load_wav_sr
    mp = MixturePredictor()
    rows = list(csv.DictReader(open(ESC / "meta" / "esc50.csv", encoding="utf-8")))
    by = {}
    for r in rows:
        by.setdefault(r["category"], []).append(ESC / "audio" / r["filename"])
    for a, b in (("dog", "rain"), ("clock_tick", "sea_waves"), ("rooster", "crackling_fire")):
        mix = mix_two(load_wav_sr(by[a][0], 8000), load_wav_sr(by[b][0], 8000))
        out = mp.predict(mix, rel=0.8)
        hit = set(out["classes"]) >= {a, b}
        print(f"{a}+{b} → {out['classes']}  全对={hit}")
