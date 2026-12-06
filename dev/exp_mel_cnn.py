"""换时频表示：用 64 带 mel 谱（高时间分辨率）替代 8 带能量图，看能否超过 v18 的 0.578。

表示对比：
  v18：8 带 × 40 帧（125 ms 帧）4 通道能量      单源 0.578
  本次：64 mel × 250 帧（20 ms 帧）对数幅度谱    —— 时间分辨率 6 倍、频率通道 8 倍

为了公平，SNN 分支（378 维）保持不变，只替换 CNN 分支的输入。

用法：python dev/exp_mel_cnn.py
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "dev"))
from official_eval import load_esc, official_folds  # noqa: E402
from exp_fullband import load_wav_sr  # noqa: E402

ESC = ROOT.parent / "audio-cnn" / "data" / "ESC-50-master"
SR, N_MEL, N_FFT, HOP = 8000, 64, 512, 160


def mel_filterbank(n_mel=N_MEL, n_fft=N_FFT, sr=SR, fmin=50.0, fmax=3800.0):
    def hz2mel(f):
        return 2595.0 * np.log10(1.0 + f / 700.0)

    def mel2hz(m):
        return 700.0 * (10 ** (m / 2595.0) - 1.0)
    mels = np.linspace(hz2mel(fmin), hz2mel(fmax), n_mel + 2)
    hz = mel2hz(mels)
    bins = np.floor((n_fft + 1) * hz / sr).astype(int)
    fb = np.zeros((n_mel, n_fft // 2 + 1), dtype=np.float32)
    for i in range(n_mel):
        l, c, r = bins[i], bins[i + 1], bins[i + 2]
        if r <= l:
            r = l + 1
        for j in range(l, min(c, fb.shape[1])):
            fb[i, j] = (j - l) / max(c - l, 1)
        for j in range(min(c, fb.shape[1]), min(r, fb.shape[1])):
            fb[i, j] = (r - j) / max(r - c, 1)
    return fb


def mel_spec(wav, fb):
    if len(wav) < N_FFT:
        wav = np.pad(wav, (0, N_FFT - len(wav)))
    n = 1 + (len(wav) - N_FFT) // HOP
    idx = np.arange(N_FFT)[None, :] + HOP * np.arange(n)[:, None]
    frames = wav[idx] * np.hanning(N_FFT)[None, :]
    spec = np.abs(np.fft.rfft(frames, axis=1))
    mel = spec @ fb.T
    return np.log1p(mel * 10.0).T.astype(np.float32)      # (64, T)


class MelCNN(nn.Module):
    def __init__(self, n_cls=50):
        super().__init__()
        self.f = nn.Sequential(
            nn.Conv2d(1, 32, 3, padding=1), nn.BatchNorm2d(32), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(32, 64, 3, padding=1), nn.BatchNorm2d(64), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(64, 128, 3, padding=1), nn.BatchNorm2d(128), nn.ReLU(), nn.MaxPool2d(2))
        self.avg = nn.AdaptiveAvgPool2d(1)
        self.mx = nn.AdaptiveMaxPool2d(1)
        self.h = nn.Sequential(nn.Dropout(0.3), nn.Linear(256, 256), nn.ReLU(),
                               nn.Dropout(0.3), nn.Linear(256, n_cls))

    def forward(self, x):
        z = self.f(x)
        return self.h(torch.cat([self.avg(z).flatten(1), self.mx(z).flatten(1)], 1))


class HybridMel(nn.Module):
    def __init__(self, n_snn=378, n_cls=50):
        super().__init__()
        self.cnn = MelCNN(n_cls)
        self.mlp = nn.Sequential(nn.Linear(n_snn, 256), nn.ReLU(), nn.Dropout(0.3))
        self.head = nn.Sequential(nn.Linear(256 + 256, 256), nn.ReLU(), nn.Dropout(0.3),
                                  nn.Linear(256, n_cls))

    def forward(self, e, x):
        z = self.cnn.f(e)
        c = torch.cat([self.cnn.avg(z).flatten(1), self.cnn.mx(z).flatten(1)], 1)
        return self.head(torch.cat([c, self.mlp(x)], 1))


def main() -> None:
    classes, y, fold_of = load_esc()
    folds = official_folds(fold_of)
    nC = len(classes)
    import csv
    rows = list(csv.DictReader(open(ESC / "meta" / "esc50.csv", encoding="utf-8")))
    by = {}
    for r in rows:
        by.setdefault(r["category"], []).append(ESC / "audio" / r["filename"])
    paths = [p for c in classes for p in by[c]]

    cache = ROOT / "runs" / "mel64_8k.npy"
    if cache.exists():
        MEL = np.load(cache)
        print(f"复用 mel {MEL.shape}")
    else:
        fb = mel_filterbank()
        W = [load_wav_sr(p, SR) for p in paths]
        t0 = time.time()
        T = 300                       # 统一到 300 帧（含 padding/裁剪）
        MEL = np.zeros((len(W), N_MEL, T), dtype=np.float32)
        for i, w in enumerate(W):
            m = mel_spec(w, fb)
            k = min(T, m.shape[1])
            MEL[i, :, :k] = m[:, :k]
        np.save(cache, MEL)
        print(f"mel 计算完成 {MEL.shape} ({time.time()-t0:.0f}s)")

    from exp_verify_second_half import build_features
    from exp_fast_stdp import NF
    PF = np.load(ROOT / "runs" / "feat_perframe.npy")
    ENV = np.load(ROOT / "runs" / "feat_frame_env12.npy")
    Xs = build_features(PF, ENV, 0, 40)

    E = torch.tensor(MEL[:, None, :, :])          # (S,1,64,T)
    accs = []
    t0 = time.time()
    for f, (tr, te) in enumerate(folds):
        mu, sd = E[tr].mean(), E[tr].std() + 1e-6
        A = (E[tr] - mu) / sd
        B = (E[te] - mu) / sd
        sm, ss = Xs[tr].mean(0), Xs[tr].std(0) + 1e-6
        Xa = torch.tensor((Xs[tr] - sm) / ss, dtype=torch.float32)
        Xb = torch.tensor((Xs[te] - sm) / ss, dtype=torch.float32)
        torch.manual_seed(1000 + f)
        m = HybridMel(Xs.shape[1], nC)
        opt = torch.optim.Adam(m.parameters(), lr=1e-3, weight_decay=1e-4)
        sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=30)
        lf = nn.CrossEntropyLoss(label_smoothing=0.05)
        yt = torch.tensor(y[tr])
        for ep in range(30):
            perm = torch.randperm(len(A))
            for i in range(0, len(perm), 64):
                ii = perm[i:i + 64]
                loss = lf(m(A[ii], Xa[ii]), yt[ii])
                opt.zero_grad(set_to_none=True)
                loss.backward()
                opt.step()
            sch.step()
        m.eval()
        with torch.no_grad():
            pr = m(B, Xb).argmax(1).numpy()
        accs.append(float(np.mean(pr == y[te])))
        print(f"  fold {f+1}: {accs[-1]:.3f}")
    print(f"mel64 + SNN 混合：{np.mean(accs):.3f} ± {np.std(accs):.3f}  ({time.time()-t0:.0f}s)")
    (ROOT / "runs" / "mel_cnn.json").write_text(json.dumps(
        {"mel_hybrid": round(float(np.mean(accs)), 4), "std": round(float(np.std(accs)), 4),
         "config": {"n_mel": N_MEL, "n_fft": N_FFT, "hop": HOP, "sr": SR, "frames": MEL.shape[2],
                    "note": "CNN 分支用 mel 谱，SNN 分支保持 378 维"}},
        ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
