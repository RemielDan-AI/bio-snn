"""把任意新音频转成系统能用的两种输入：mel 谱 + 384 维特征，并给出当前模型的判断。

用法：
    python dev/new_audio_predict.py --file data/boiling_8k.wav [--max-chunks 40]
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "dev"))
from exp_fast_stdp import FastSTDPNet, NF, FIELD  # noqa: E402
from exp_fullband import NetBand  # noqa: E402
from exp_mel_cnn import HybridMel, mel_filterbank, mel_spec  # noqa: E402
from exp_sound_type_features import type_stats  # noqa: E402
from exp_verify_second_half import build_features  # noqa: E402

SR, NCH, N, L = 8000, 8, 330, (330 / 1200.0) ** (1 / 3)
DG, SG, AP, AM, TAU = 2.0, 1.0, 0.4, 0.2, 2.4
FRAMES = 300


def snn_features(wav: np.ndarray):
    """返回 384 维（378 = 330 计数 + 48 时间，+ 6 类型统计量）。"""
    net_in = NetBand(n=N, n_ch=NCH, L=L, seed=1, sr=SR, fmin=100, fmax=3500)
    net = FastSTDPNet(n=N, n_ch=NCH, L=L, seed=1, a_plus=AP)
    net.ch_freq = np.geomspace(100, 3500, NCH)
    env = net_in.band_energy(wav)
    w = net.w_base.copy()
    V = np.zeros(net.n)
    pd = np.zeros(net.n)
    prev = np.zeros(net.n, dtype=bool)
    tp = np.zeros(net.n, np.float32)
    tq = np.zeros(net.n, np.float32)
    d = float(np.exp(-1.0 / TAU))
    counts = np.zeros((NF, net.n), dtype=np.float32)
    for t in range(NF):
        drive = env[t][net.ch]
        for _ in range(30):
            V0 = V.copy()
            act = prev[net.pre].astype(np.float32)
            syn = np.bincount(net.post, weights=w * act * net.sg, minlength=net.n)
            fld = FIELD * np.bincount(net.f_to, weights=pd[net.f_from] * net.f_decay,
                                      minlength=net.n) if len(net.f_to) else np.zeros(net.n)
            V += (1.0 / net.tau_m) * (drive * DG + syn * SG + fld - V) - 0.01
            spk = V > 2.0
            V[spk] = 0.0
            pd[:] = np.abs(V - V0)
            counts[t] += spk
            sf = spk.astype(np.float32)
            w += AP * sf[net.post] * tp[net.pre]
            w -= AM * sf[net.pre] * tq[net.post]
            np.clip(w, 0.05, 8.0, out=w)
            tp = d * tp + sf
            tq = d * tq + sf
            prev = spk
    # 12 带逐帧能量 → 48 维时间特征
    seg = len(wav) // NF
    bw = (SR / 2) / 12
    env12 = np.zeros((NF, 12), dtype=np.float32)
    for t in range(NF):
        x = wav[t * seg:(t + 1) * seg]
        if len(x) < 16:
            x = np.pad(x, (0, 16 - len(x)))
        spec = np.abs(np.fft.rfft(x))
        f = np.fft.rfftfreq(len(x), 1.0 / SR)
        for i in range(12):
            m = (f >= i * bw) & (f < (i + 1) * bw)
            env12[t, i] = spec[m].mean() if m.any() else 0
    env12 = np.log1p(env12)
    t = []
    for k in range(12):
        v = env12[:, k]
        mu, sd = v.mean(), v.std()
        cv = sd / (mu + 1e-6)
        rng = v.max() - v.min()
        s = v - v.mean()
        if len(s) > 2:
            ac = np.correlate(s, s, "full")[len(s) - 1:]
            ac = ac / (ac[0] + 1e-9)
            peak = ac[1:10].max() if len(ac) > 10 else 0.0
        else:
            peak = 0.0
        t.extend([mu, cv, rng, peak])
    base = np.concatenate([counts.sum(0), np.array(t, dtype=np.float32)])
    return np.concatenate([base, type_stats(wav)]).astype(np.float32)


class ModelV21:
    def __init__(self):
        d = torch.load(ROOT / "models" / "mel-hybrid-v21.pt", map_location="cpu", weights_only=False)
        self.classes = d["classes"]
        self.norm = d["norm"]
        nC = len(self.classes)
        self.m = HybridMel(384, nC)
        self.m.load_state_dict(d["state_dict"])
        self.m.eval()
        self.fb = mel_filterbank()

    def embed(self, wav: np.ndarray):
        """返回 (logits, 512 维嵌入)。"""
        mel = mel_spec(wav, self.fb)
        if mel.shape[1] < FRAMES:
            mel = np.pad(mel, ((0, 0), (0, FRAMES - mel.shape[1])))
        mel = mel[:, :FRAMES]
        x = snn_features(wav)
        e = torch.tensor((mel - self.norm["mu"]) / (self.norm["sd"] + 1e-6),
                         dtype=torch.float32)[None, None]
        sm = np.array(self.norm["sm"], dtype=np.float32)
        ss = np.array(self.norm["ss"], dtype=np.float32)
        xt = torch.tensor(((x - sm) / (ss + 1e-6))[None, :], dtype=torch.float32)
        with torch.no_grad():
            z = self.m.cnn.f(e[:, :, :, 0:250])
            c = torch.cat([self.m.cnn.avg(z).flatten(1), self.m.cnn.mx(z).flatten(1)], 1)
            h = self.m.mlp(xt)
            emb = torch.cat([c, h], 1)[0].numpy()
            logit = (self.m.head(torch.cat([c, h], 1)))[0].numpy()
        return logit, emb


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--file", required=True)
    ap.add_argument("--max-chunks", type=int, default=40)
    ap.add_argument("--chunk-sec", type=float, default=5.0)
    a = ap.parse_args()

    from scipy.io import wavfile
    fs, x = wavfile.read(a.file)
    x = x.astype(np.float32)
    if x.ndim > 1:
        x = x.mean(1)
    if x.dtype.kind in "iu":
        x = x / (np.iinfo(x.dtype).max + 1e-9)
    if fs != SR:
        from scipy.signal import resample_poly
        g = np.gcd(SR, int(fs))
        x = resample_poly(x, SR // g, int(fs) // g).astype(np.float32)
    n = int(a.chunk_sec * SR)
    nch = min(a.max_chunks, len(x) // n)
    print(f"{a.file}: {len(x)/SR:.1f} 秒 → 取 {nch} 个 {a.chunk_sec} 秒块")

    mv = ModelV21()
    from collections import Counter
    cnt = Counter()
    rows = []
    for i in range(nch):
        seg = x[i * n:(i + 1) * n]
        logit, emb = mv.embed(seg)
        p = np.exp(logit - logit.max()); p /= p.sum()
        top = np.argsort(-p)[:3]
        cnt[mv.classes[top[0]]] += 1
        rows.append({"chunk": i, "top1": mv.classes[top[0]], "p1": round(float(p[top[0]]), 3),
                     "top3": [mv.classes[j] for j in top]})
        if i < 12:
            print(f"  #{i:02d} {mv.classes[top[0]]:20s} {p[top[0]]:.3f}   前三 {[mv.classes[j] for j in top]}")
    print(f"\n{ nch } 块的 top1 分布：{cnt.most_common(6)}")
    out = ROOT / "runs" / (Path(a.file).stem + "_predict.json")
    out.write_text(json.dumps({"file": a.file, "n_chunks": nch, "rows": rows,
                               "dist": dict(cnt)}, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"→ {out}")


if __name__ == "__main__":
    main()
