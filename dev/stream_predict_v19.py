"""流式 mel 推理接口（v19 默认）：2.5 秒给第一印象，5 秒给确认答案。

    from stream_predict_v19 import StreamPredictorV19
    sp = StreamPredictorV19()          # models/stream-hybrid-v19.pt
    sp.predict(wav)                    # 默认 tau=0.40

返回 {"first","first_conf","final","final_conf","confirmed","support",
      "second_half","second_half_support"}
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "dev"))
from exp_fast_stdp import FastSTDPNet, NF, FIELD  # noqa: E402
from exp_fullband import NetBand  # noqa: E402
from exp_mel_cnn import HybridMel, mel_filterbank, mel_spec  # noqa: E402

SR, NCH, N, L = 8000, 8, 330, (330 / 1200.0) ** (1 / 3)
DG, SG, AP, AM, TAU = 2.0, 1.0, 0.4, 0.2, 2.4


class StreamPredictorV19:
    def __init__(self, ckpt: Path | None = None):
        ckpt = ckpt or (ROOT / "models" / "stream-hybrid-v19.pt")
        d = torch.load(ckpt, map_location="cpu", weights_only=False)
        self.classes = d["classes"]
        self.config = d["config"]
        nC = len(self.classes)
        self.models = {}
        for k in ("A", "C", "B"):
            m = HybridMel(378, nC)
            m.load_state_dict(d[k]["state_dict"])
            m.eval()
            self.models[k] = (m, d[k]["norm"], d[k]["frames"])
        self.fb = mel_filterbank()
        self.net_in = NetBand(n=N, n_ch=NCH, L=L, seed=1, sr=SR, fmin=100, fmax=3500)
        self.snn = FastSTDPNet(n=N, n_ch=NCH, L=L, seed=1, a_plus=AP)
        self.snn.ch_freq = np.geomspace(100, 3500, NCH)

    def _snn(self, wav):
        env = self.net_in.band_energy(wav)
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
        # 12 带逐帧能量（时间特征）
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
                mm = (f >= i * bw) & (f < (i + 1) * bw)
                env12[t, i] = spec[mm].mean() if mm.any() else 0
        return counts, np.log1p(env12)

    def _xs(self, counts, env12, a, b):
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
        return np.concatenate([xc, np.array(t, dtype=np.float32)])

    def _predict(self, key, mel, xs):
        m, norm, (a, b) = self.models[key]
        seg = mel[:, a:b][None, None, :, :]
        e = torch.tensor((seg - norm["mu"]) / (norm["sd"] + 1e-6), dtype=torch.float32)
        sm = np.array(norm["sm"], dtype=np.float32)
        ss = np.array(norm["ss"], dtype=np.float32)
        x = torch.tensor(((xs - sm) / (ss + 1e-6))[None, :], dtype=torch.float32)
        with torch.no_grad():
            p = torch.softmax(m(e, x), 1).numpy()[0]
        return int(p.argmax()), float(p.max()), p

    def predict(self, wav: np.ndarray, tau: float = 0.40, reject_below: float = 0.50) -> dict:
        mel = mel_spec(wav, self.fb)
        T = self.config["frames"]
        if mel.shape[1] < T:
            mel = np.pad(mel, ((0, 0), (0, T - mel.shape[1])))
        mel = mel[:, :T]
        counts, env12 = self._snn(wav)
        a, ca, pA = self._predict("A", mel, self._xs(counts, env12, 0, 20))
        c, cc, pC = self._predict("C", mel, self._xs(counts, env12, 20, 40))
        b, cb, pB = self._predict("B", mel, self._xs(counts, env12, 0, 40))
        support = float(pB[a])
        confirmed = support >= tau
        final = a if confirmed else b
        # 开集拒识：全量模型对最终答案的把握不足 → unknown
        top_conf = float(pB[b])
        rejected = top_conf < reject_below
        return {"first": self.classes[a], "first_conf": round(ca, 3),
                "final": "unknown" if rejected else self.classes[final],
                "final_conf": round(top_conf, 3),
                "confirmed": bool(confirmed) and not rejected,
                "rejected": bool(rejected),
                "support": round(support, 3),
                "top1_if_rejected": (self.classes[b] if rejected else None),
                "second_half": self.classes[c],
                "second_half_support": round(float(pC[a]), 3)}

    def predict_long(self, wav: np.ndarray, chunk_sec: float = 5.0, hop_sec: float | None = None,
                     tau: float = 0.40, reject_below: float = 0.50) -> dict:
        """长音频：切成 5 秒块逐块预测，返回时间轴与汇总。

        chunk_sec : 每块长度（默认 5.0，模型原生长度）
        hop_sec   : 步长（默认 chunk_sec/2，即半重叠；重叠能抬高跨切点声音的置信度）

        返回：
          chunks   每个块的 start/end/final/final_conf/rejected
          timeline 按时间排序的 [(start, class)]
          summary  按「每类最高置信度」合并后的 [(class, conf)]
        """
        from collections import defaultdict
        n = int(chunk_sec * SR)
        step = int((hop_sec if hop_sec is not None else chunk_sec / 2) * SR)
        if len(wav) <= n:
            o = self.predict(wav, tau=tau, reject_below=reject_below)
            return {"chunks": [{"start": 0.0, "end": round(len(wav) / SR, 2), **o}],
                    "timeline": [(0.0, o["final"])],
                    "summary": [(o["final"], o["final_conf"])], "n_chunks": 1,
                    "rejected_chunks": int(o["rejected"])}
        chunks = []
        for s in range(0, len(wav) - n + 1, step):
            seg = wav[s:s + n]
            o = self.predict(seg, tau=tau, reject_below=reject_below)
            chunks.append({"start": round(s / SR, 2), "end": round((s + n) / SR, 2), **o})
        best = defaultdict(float)
        for c in chunks:
            if not c["rejected"]:
                best[c["final"]] = max(best[c["final"]], c["final_conf"])
        summary = sorted(((k, round(v, 3)) for k, v in best.items()), key=lambda x: -x[1])
        timeline = [(c["start"], c["final"]) for c in chunks]
        return {"chunks": chunks, "timeline": timeline, "summary": summary,
                "n_chunks": len(chunks),
                "rejected_chunks": sum(1 for c in chunks if c["rejected"])}


if __name__ == "__main__":
    import csv
    ESC = ROOT.parent / "audio-cnn" / "data" / "ESC-50-master"
    from exp_fullband import load_wav_sr
    sp = StreamPredictorV19()
    rows = list(csv.DictReader(open(ESC / "meta" / "esc50.csv", encoding="utf-8")))
    for cat in ("dog", "rain", "clock_tick", "sea_waves", "rooster"):
        r = next(x for x in rows if x["category"] == cat)
        w = load_wav_sr(ESC / "audio" / r["filename"], 8000)
        print(f"{cat:12s} →", sp.predict(w))
