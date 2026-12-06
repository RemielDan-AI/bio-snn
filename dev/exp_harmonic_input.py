"""谐波输入：每个神经元分配一个频率，按该频率的**相位**在帧内注入一个脉冲。

原输入（对照）：每帧给每个神经元一个**恒定电流** = 它所属带的能量。
本实现（谐波）：
  1. 每个神经元 i 分配一个固定频率 f_i（对数间隔 100–3500 Hz，共 N=330 个）
  2. 每帧对 125 ms 窗做 FFT，取 X(f_i) 的幅度 A_i 与相位 φ_i
  3. 把 30 个 LIF 步当作帧内时间轴：在 t_i = φ_i/(2π)×30 那一步，
     给神经元 i 注入一个电流脉冲（幅度 ∝ A_i）
  → 相位相近的神经元同时被驱动，相位不同的逐个被驱动（"按相位一个一个输入"）

对照：
  DC      现行：每帧恒定电流 = 所属带能量
  HARM    谐波相位脉冲

两者都用同一套 N=330、L=0.65、STDP、官方 5 折、MLP 读出。

用法：python dev/exp_harmonic_input.py
"""
from __future__ import annotations

import json
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "dev"))
from official_eval import load_esc, official_folds, eval_both  # noqa: E402
from run_eval import load_temporal  # noqa: E402
from exp_fast_stdp import FastSTDPNet, NF, FIELD  # noqa: E402
from exp_fullband import load_wav_sr  # noqa: E402

ESC = ROOT.parent / "audio-cnn" / "data" / "ESC-50-master"
SR = 8000
N, L = 330, (330 / 1200.0) ** (1 / 3)
DG, SG, AP, AM, TAU = 2.0, 1.0, 0.4, 0.2, 2.4
STEPS = 30
F_LO, F_HI = 100.0, 3500.0


def frame_spectrum(wav, nf=NF):
    """把波形切成 nf 帧，每帧做 FFT，返回 (nf, nfreq) 的复数谱。"""
    seg = len(wav) // nf
    out = []
    for t in range(nf):
        x = wav[t * seg:(t + 1) * seg]
        out.append(np.fft.rfft(x * np.hanning(len(x))))
    return np.array(out), np.fft.rfftfreq(seg, 1 / SR)


def run_harmonic(net, wav, freqs, gain=A_G if False else 1.0):
    spec, fbin = frame_spectrum(wav)
    # 每个神经元取它自己频率最近的 bin
    idx = np.searchsorted(fbin, freqs)
    idx = np.clip(idx, 0, len(fbin) - 1)
    amp = np.abs(spec)[:, idx]                    # (nf, N)
    pha = np.angle(spec)[:, idx]                  # (nf, N)
    amp = amp / (amp.max() + 1e-12)               # 归一化到 0~1
    step_i = np.floor((pha / (2 * np.pi)) % 1.0 * STEPS).astype(int) % STEPS
    V = np.zeros(net.n)
    pd = np.zeros(net.n)
    prev = np.zeros(net.n, dtype=bool)
    tp = np.zeros(net.n, np.float32)
    tq = np.zeros(net.n, np.float32)
    d = float(np.exp(-1.0 / TAU))
    c = np.zeros(net.n, int)
    for t in range(net.nf):
        for k in range(STEPS):
            V0 = V.copy()
            drive = np.where(step_i[t] == k, amp[t] * gain * 20.0, 0.0)
            act = prev[net.pre].astype(np.float32)
            syn = np.bincount(net.post, weights=net.w_base * act * net.sg, minlength=net.n)
            fld = FIELD * np.bincount(net.f_to, weights=pd[net.f_from] * net.f_decay,
                                      minlength=net.n) if len(net.f_to) else np.zeros(net.n)
            V += (1.0 / net.tau_m) * (drive * DG + syn * SG + fld - V) - 0.01
            spk = V > 2.0
            V[spk] = 0.0
            pd[:] = np.abs(V - V0)
            c += spk.astype(int)
            prev = spk
            # 样本内 STDP（与基线一致）
            sf = spk.astype(np.float32)
            tp = d * tp + sf
            tq = d * tq + sf
    return c


def main() -> None:
    classes, y, fold_of = load_esc(ESC / "meta" / "esc50.csv")
    folds = official_folds(fold_of)
    nC = len(classes)
    import csv
    rows = list(csv.DictReader(open(ESC / "meta" / "esc50.csv", encoding="utf-8")))
    by = defaultdict(list)
    for r in rows:
        by[r["category"]].append(ESC / "audio" / r["filename"])
    paths = [p for c in classes for p in by[c]]
    W = [load_wav_sr(p, SR) for p in paths]
    temporal = load_temporal(ESC)["temporal_feats"]
    T = np.array([temporal(w, n_frames=NF) for w in W], dtype=np.float32)

    net = FastSTDPNet(n=N, L=L, a_plus=AP)
    freqs = np.geomspace(F_LO, F_HI, N)

    out = {}
    for name in ("HARM", "DC"):
        cache = ROOT / "runs" / f"feat_{name}.npz"
        t0 = time.time()
        if cache.exists():
            F = np.load(cache)["F"]
            print(f"{name}: 复用缓存", end="  ")
        else:
            if name == "HARM":
                F = np.array([run_harmonic(net, w, freqs) for w in W], dtype=np.float32)
            else:
                from exp_fullband import NetBand, run_one
                nb = NetBand(n=N, n_ch=12, L=L, seed=1, sr=SR, fmin=100, fmax=3500)
                F = np.array([run_one(nb, w) for w in W], dtype=np.float32)
            np.savez_compressed(cache, F=F)
            print(f"{name}: 提取 {time.time()-t0:.0f}s", end="  ")
        X = np.hstack([F, T])
        r = eval_both(X, y, nC, folds)
        out[name] = r
        print(f"MLP {r['mlp']:.3f} ± {r['mlp_std']:.3f}  发放 {(F>0).mean()*100:.1f}%  "
              f"维度 {X.shape[1]}")

    (ROOT / "runs" / "harmonic_input.json").write_text(
        json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print("\n→ runs/harmonic_input.json")


if __name__ == "__main__":
    main()
