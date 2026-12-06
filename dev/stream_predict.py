"""流式混合推理接口（v18 默认）：4 通道 + 平均⊕最大池化。

    from stream_predict import StreamPredictor
    sp = StreamPredictor()            # models/stream-hybrid-v18.pt
    sp.predict(wav)                   # 默认 tau=0.40

返回 {"first","first_conf","final","final_conf","confirmed","support",
      "second_half","second_half_support"}

通道：幅度包络、RMS 能量、两者的 1 秒平滑（双时间尺度）
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from scipy.signal import butter, filtfilt

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "dev"))
from exp_fast_stdp import FastSTDPNet, NF, FIELD  # noqa: E402
from exp_fullband import NetBand  # noqa: E402

SR, NCH, N, L = 8000, 8, 330, (330 / 1200.0) ** (1 / 3)
DG, SG, AP, AM, TAU = 2.0, 1.0, 0.4, 0.2, 2.4


def _smooth(x, k=8):
    """沿帧轴做 k 帧盒式平滑（1 秒 ≈ 8 帧）。"""
    if k <= 1:
        return x
    pad = k // 2
    xp = np.pad(x, ((pad, pad), (0, 0)), mode="edge")
    c = np.cumsum(xp, axis=0)
    return (c[k:] - c[:-k]) / k


def _net(n_frames, n_snn, n_cls=50):
    class M(nn.Module):
        def __init__(self):
            super().__init__()
            self.f = nn.Sequential(
                nn.Conv2d(4, 32, 3, padding=1), nn.BatchNorm2d(32), nn.ReLU(), nn.MaxPool2d(2),
                nn.Conv2d(32, 64, 3, padding=1), nn.BatchNorm2d(64), nn.ReLU(), nn.MaxPool2d(2),
                nn.Conv2d(64, 128, 3, padding=1), nn.BatchNorm2d(128), nn.ReLU())
            self.avg = nn.AdaptiveAvgPool2d(1)
            self.mx = nn.AdaptiveMaxPool2d(1)
            self.mlp = nn.Sequential(nn.Linear(n_snn, 256), nn.ReLU())
            self.h = nn.Sequential(nn.Dropout(0.0), nn.Linear(256 + 256, 256), nn.ReLU(),
                                   nn.Dropout(0.0), nn.Linear(256, n_cls))

        def forward(self, e, x):
            z = self.f(e)
            v = torch.cat([self.avg(z).flatten(1), self.mx(z).flatten(1), self.mlp(x)], 1)
            return self.h(v)
    return M()


class StreamPredictor:
    def __init__(self, ckpt: Path | None = None):
        ckpt = ckpt or (ROOT / "models" / "stream-hybrid-v18.pt")
        d = torch.load(ckpt, map_location="cpu", weights_only=False)
        self.classes = d["classes"]
        self.config = d["config"]
        nC = len(self.classes)
        self.models = {}
        for k in ("A", "C", "B"):
            m = _net(d[k]["n_frames"], 378, nC)
            m.load_state_dict(d[k]["state_dict"])
            m.eval()
            self.models[k] = (m, d[k]["norm"], d[k]["n_frames"])
        self.net_in = NetBand(n=N, n_ch=NCH, L=L, seed=1, sr=SR, fmin=100, fmax=3500)
        self.snn = FastSTDPNet(n=N, n_ch=NCH, L=L, seed=1, a_plus=AP)
        self.snn.ch_freq = np.geomspace(100, 3500, NCH)

    def _run(self, wav):
        env_amp = self.net_in.band_energy(wav)                # (40,8) 幅度包络
        # RMS 通道
        seg = len(wav) // NF
        env_rms = np.zeros((NF, NCH), dtype=np.float32)
        for c, f0 in enumerate(self.snn.ch_freq):
            lo = max(20.0, f0 * 0.7) / (SR / 2)
            hi = min(SR / 2 - 1, f0 * 1.4) / (SR / 2)
            if lo >= hi:
                continue
            b, a = butter(2, [lo, hi], btype="band")
            f = filtfilt(b, a, wav)
            for t in range(NF):
                s = f[t * seg:(t + 1) * seg]
                if len(s):
                    env_rms[t, c] = (s ** 2).mean()
        env_rms = np.log1p(env_rms * 100)
        # SNN 计数
        net = self.snn
        w = net.w_base.copy()
        V = np.zeros(net.n)
        pd = np.zeros(net.n)
        prev = np.zeros(net.n, dtype=bool)
        tp = np.zeros(net.n, np.float32)
        tq = np.zeros(net.n, np.float32)
        d = float(np.exp(-1.0 / TAU))
        counts = np.zeros((NF, net.n), dtype=np.float32)
        for t in range(NF):
            drive = env_amp[t][net.ch]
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
        # 12 带逐帧能量（时间特征）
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
        return env_amp, env_rms, counts, np.log1p(env12)

    def _feat(self, env_amp, env_rms, counts, env12, a, b):
        xc = counts[a:b].sum(0)
        e = env12[a:b]
        t = []
        for k in range(e.shape[1]):
            v = e[:, k]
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
        xs = np.concatenate([xc, np.array(t, dtype=np.float32)])
        chans = np.stack([env_amp[a:b], env_rms[a:b],
                          _smooth(env_amp[a:b]), _smooth(env_rms[a:b])], 0)   # (4,T,8)
        emap = chans.transpose(0, 2, 1)[None]                                  # (1,4,8,T)
        return emap.astype(np.float32), xs

    def _predict(self, key, emap, xs):
        m, norm, _ = self.models[key]
        mu = np.array(norm["mu"], dtype=np.float32).reshape(1, -1, 1, 1)
        sd = np.array(norm["sd"], dtype=np.float32).reshape(1, -1, 1, 1)
        e = torch.tensor((emap - mu) / (sd + 1e-6), dtype=torch.float32)
        sm = np.array(norm["sm"], dtype=np.float32)
        ss = np.array(norm["ss"], dtype=np.float32)
        x = torch.tensor(((xs - sm) / (ss + 1e-6))[None, :], dtype=torch.float32)
        with torch.no_grad():
            p = torch.softmax(m(e, x), 1).numpy()[0]
        return int(p.argmax()), float(p.max()), p

    def predict(self, wav: np.ndarray, tau: float = 0.40) -> dict:
        env_amp, env_rms, counts, env12 = self._run(wav)
        emA, xsA = self._feat(env_amp, env_rms, counts, env12, 0, 20)
        emC, xsC = self._feat(env_amp, env_rms, counts, env12, 20, 40)
        emB, xsB = self._feat(env_amp, env_rms, counts, env12, 0, 40)
        a, ca, pA = self._predict("A", emA, xsA)
        c, cc, pC = self._predict("C", emC, xsC)
        b, cb, pB = self._predict("B", emB, xsB)
        support = float(pB[a])
        confirmed = support >= tau
        final = a if confirmed else b
        return {"first": self.classes[a], "first_conf": round(ca, 3),
                "final": self.classes[final],
                "final_conf": round(ca if confirmed else cb, 3),
                "confirmed": bool(confirmed), "support": round(support, 3),
                "second_half": self.classes[c],
                "second_half_support": round(float(pC[a]), 3)}


if __name__ == "__main__":
    import csv
    ESC = ROOT.parent / "audio-cnn" / "data" / "ESC-50-master"
    from exp_fullband import load_wav_sr
    sp = StreamPredictor()
    rows = list(csv.DictReader(open(ESC / "meta" / "esc50.csv", encoding="utf-8")))
    for cat in ("dog", "rain", "clock_tick", "sea_waves", "rooster"):
        r = next(x for x in rows if x["category"] == cat)
        w = load_wav_sr(ESC / "audio" / r["filename"], 8000)
        print(f"{cat:12s} →", sp.predict(w))
