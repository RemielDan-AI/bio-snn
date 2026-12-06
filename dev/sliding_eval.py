"""滑窗推理：把 20 分钟连续录音按 5 秒窗跑，再对逐窗结果做时序聚合。

两个模型对比：
  m2s-core50-ft.pt     只用 ESC 训练（没见过这些真实录音）→ 诚实评估
  m2s-core50-extras.pt 见过（rain/wave/birds/crackle/clock 都进过训练）→ 只能作对照

窗长 5 秒、步长 5 秒（不重叠）。聚合方式：
  window   每个窗自己 argmax（基线）
  vote     全文件多数投票
  meanprob 全文件平均概率取 argmax
  maxprob  全文件取每类最大概率再 argmax

用法：python dev/sliding_eval.py
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "dev"))
from run_eval import load_snn, load_temporal  # noqa: E402

from scipy.io import wavfile                   # noqa: E402
from scipy.signal import resample_poly         # noqa: E402

ESC = ROOT.parent / "audio-cnn" / "data" / "ESC-50-master"
REAL = ROOT / "data" / "data"
MODELS = ROOT / "models"
SR = 8000
NF = 40
FIELD = 0.5

FILE2CLASS = {"rain": "rain", "wave": "sea_waves", "birds": "chirping_birds",
              "crackle": "crackling_fire", "clock_fast": "clock_tick",
              "clock_slow": "clock_tick"}


def load_wav(p: Path) -> np.ndarray:
    fs, x = wavfile.read(p)
    x = x.astype(np.float32)
    if x.ndim > 1:
        x = x.mean(1)
    if fs != SR:
        g = np.gcd(SR, fs)
        x = resample_poly(x, SR // g, fs // g)
    return x


def make_class(Net):
    class N(Net):
        def run(self, wav):
            env = self.band_energy(wav)
            V = np.zeros(self.n)
            pd = np.zeros(self.n)
            c = np.zeros(self.n, int)
            for t in range(self.nf):
                drive = env[t][self.ch]
                for _ in range(30):
                    V0 = V.copy()
                    act = (V[self.pre] > 2.0).astype(float)
                    sg = np.where(self.is_e[self.pre], 1.0, -1.0)
                    syn = np.bincount(self.post, weights=self.w * act * sg, minlength=self.n)
                    fld = FIELD * np.bincount(self.f_to, weights=pd[self.f_from] * self.f_decay,
                                              minlength=self.n)
                    V += (1.0 / self.tau_m) * (drive * 5.0 + syn * 0.05 + fld - V) - 0.01
                    spk = V > 2.0
                    V[spk] = 0.0
                    pd[:] = np.abs(V - V0)
                    c += spk.astype(int)
            return c

    return N


def load_model(path: Path, dim: int):
    ck = torch.load(path, map_location="cpu", weights_only=False)
    m = nn.Linear(dim, len(ck["classes"]))
    m.load_state_dict(ck["state_dict"])
    m.eval()
    return m, ck["mu"], ck["sd"], ck["classes"]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--win", type=float, default=5.0)
    ap.add_argument("--stride", type=float, default=5.0)
    args = ap.parse_args()

    import csv
    rows = list(csv.DictReader(open(ESC / "meta" / "esc50.csv", encoding="utf-8")))
    classes = sorted({r["category"] for r in rows})
    proto_dim = 1248

    ns = load_snn(ESC)
    Net, temporal = ns["Net"], load_temporal(ESC)["temporal_feats"]
    net = make_class(Net)(n_frames=NF, tau_m=20.0, seed=1)

    def feats(w):
        return np.concatenate([net.run(w), temporal(w, n_frames=NF)])

    models = {}
    for name in ("m2s-core50-ft.pt", "m2s-core50-extras.pt"):
        p = MODELS / name
        if p.exists():
            key = "ft" if name.endswith("-ft.pt") else "extras"
            models[key] = load_model(p, proto_dim)
    print(f"模型: {list(models)}")

    win, hop = int(args.win * SR), int(args.stride * SR)
    out = {}
    t0 = time.time()
    for f in sorted(REAL.glob("*.wav")):
        truth = FILE2CLASS.get(f.stem)
        if truth not in classes:
            continue
        w = load_wav(f)
        starts = range(0, len(w) - win + 1, hop)
        segs = [w[s:s + win] for s in starts]
        F = np.array([feats(x / (np.abs(x).max() + 1e-9)) for x in segs])
        print(f"  {f.stem}: {len(segs)} 窗 ({time.time()-t0:.0f}s)")

        entry = {"class": truth, "windows": len(segs), "models": {}}
        for name, (m, mu, sd, cls_list) in models.items():
            with torch.no_grad():
                S = torch.sigmoid(m(torch.tensor((F - mu) / sd, dtype=torch.float32))).numpy()
            ti = cls_list.index(truth)
            pred = S.argmax(1)
            win_acc = float(np.mean(pred == ti))
            vote = Counter(pred).most_common(1)[0][0]
            meanp = int(S.mean(0).argmax())
            maxp = int(S.max(0).argmax())
            entry["models"][name] = {
                "window_acc": round(win_acc, 3),
                "vote": cls_list[vote], "vote_ok": bool(vote == ti),
                "meanprob": cls_list[meanp], "meanprob_ok": bool(meanp == ti),
                "maxprob": cls_list[maxp], "maxprob_ok": bool(maxp == ti),
                "true_prob_mean": round(float(S[:, ti].mean()), 3),
            }
        out[f.stem] = entry

    print(f"\n{'文件':12s} {'真实类':16s} {'窗数':>5s} " + " ".join(f"{n:>22s}" for n in models))
    for k, v in out.items():
        row = f"{k:12s} {v['class']:16s} {v['windows']:5d} "
        for name in models:
            mm = v["models"][name]
            row += f"  窗{mm['window_acc']:.2f}→vote{'✓' if mm['vote_ok'] else '✗'} " \
                   f"mean{'✓' if mm['meanprob_ok'] else '✗'} "
        print(row)

    for name in models:
        wa = np.mean([v["models"][name]["window_acc"] for v in out.values()])
        va = np.mean([v["models"][name]["vote_ok"] for v in out.values()])
        ma = np.mean([v["models"][name]["meanprob_ok"] for v in out.values()])
        print(f"\n{name}: 窗级准确率 {wa:.3f}  多数投票 {va:.3f}  平均概率 {ma:.3f}")

    (ROOT / "runs" / "sliding_eval.json").write_text(
        json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print("→ runs/sliding_eval.json")


if __name__ == "__main__":
    main()
