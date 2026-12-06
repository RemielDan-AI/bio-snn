"""开集拒识：给单源流式模型定一个「不认识就说不认识」的阈值。

方法：
  1. 用 B'（全 5 秒）跑官方 5 折 CV，收集**集内**样本的最大概率分布
  2. 构造**集外**样本，测同一模型的最大概率分布：
       - 双源混合（不是任何单一类）
       - 白噪声
       - 时间倒放（仍是同类内容，用作「不该拒」的对照）
  3. 给出「接受/拒绝」曲线，选一个阈值：集内保留 ≥90%，集外拒掉 ≥90%

用法：python dev/exp_open_set.py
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
from exp_mel_cnn import HybridMel, mel_filterbank, mel_spec  # noqa: E402
from exp_verify_second_half import build_features  # noqa: E402
from exp_fullband import load_wav_sr  # noqa: E402

ESC = ROOT.parent / "audio-cnn" / "data" / "ESC-50-master"
SR, T = 8000, 300
EPOCHS = 30


def main() -> None:
    classes, y, fold_of = load_esc()
    folds = official_folds(fold_of)
    nC = len(classes)
    MEL = np.load(ROOT / "runs" / "mel64_8k.npy")
    PF = np.load(ROOT / "runs" / "feat_perframe.npy")
    ENV = np.load(ROOT / "runs" / "feat_frame_env12.npy")
    Xs = build_features(PF, ENV, 0, 40)

    E = torch.tensor(MEL[:, None, :, 0:250])
    inset_maxp = np.zeros(len(y))
    inset_correct = np.zeros(len(y), dtype=bool)

    t0 = time.time()
    for f, (tr, te) in enumerate(folds):
        mu, sd = E[tr].mean(), E[tr].std() + 1e-6
        A = (E[tr] - mu) / sd
        B = (E[te] - mu) / sd
        sm, ss = Xs[tr].mean(0), Xs[tr].std(0) + 1e-6
        Xa = torch.tensor((Xs[tr] - sm) / ss, dtype=torch.float32)
        Xb = torch.tensor((Xs[te] - sm) / ss, dtype=torch.float32)
        torch.manual_seed(200 + f)
        m = HybridMel(Xs.shape[1], nC)
        opt = torch.optim.Adam(m.parameters(), lr=1e-3, weight_decay=1e-4)
        sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=EPOCHS)
        lf = nn.CrossEntropyLoss(label_smoothing=0.05)
        yt = torch.tensor(y[tr])
        for ep in range(EPOCHS):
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
            p = torch.softmax(m(B, Xb), 1).numpy()
        inset_maxp[te] = p.max(1)
        inset_correct[te] = p.argmax(1) == y[te]
        print(f"  fold {f+1} 完成 ({time.time()-t0:.0f}s)", flush=True)
    print(f"集内：准确率 {inset_correct.mean():.3f}  最大概率中位数 {np.median(inset_maxp):.3f}")

    # 集外：混合（用缓存的 mel）
    md = np.load(ROOT / "runs" / "mel_mix.npz")
    mel_mix = md["mel"]
    grp = md["grp"]
    idx = np.where(grp == 1)[0][:600]
    Eo = torch.tensor(mel_mix[idx][:, None, :, :][:, :, :, 0:250])
    # 用最后一折的归一化做近似
    Bo = (Eo - mu) / sd
    with torch.no_grad():
        po = torch.softmax(m(Bo, Xb[:len(Eo)] if len(Xb) >= len(Eo) else Xb.mean(0, keepdim=True).repeat(len(Eo), 1)), 1).numpy()
    mix_maxp = po.max(1)

    # 集外：白噪声
    fb = mel_filterbank()
    rng = np.random.default_rng(0)
    noise_maxp = []
    for _ in range(120):
        w = rng.normal(0, 0.1, 40000).astype(np.float32)
        mm = mel_spec(w, fb)
        out = np.zeros((64, T), dtype=np.float32)
        k = min(T, mm.shape[1])
        out[:, :k] = mm[:, :k]
        e = torch.tensor(out[None, None, :, 0:250])
        with torch.no_grad():
            pn = torch.softmax(m((e - mu) / sd, Xb[:1]), 1).numpy()[0]
        noise_maxp.append(float(pn.max()))
    noise_maxp = np.array(noise_maxp)

    out = {"inset": {"acc": round(float(inset_correct.mean()), 4),
                     "maxp_median": round(float(np.median(inset_maxp)), 4),
                     "maxp_p10": round(float(np.percentile(inset_maxp, 10)), 4)},
           "mixture_ood": {"maxp_median": round(float(np.median(mix_maxp)), 4)},
           "noise_ood": {"maxp_median": round(float(np.median(noise_maxp)), 4)}}
    print(f"集外（混合）最大概率中位数 {np.median(mix_maxp):.3f}")
    print(f"集外（白噪）最大概率中位数 {np.median(noise_maxp):.3f}")

    print(f"\n{'阈值':>6s} {'集内保留':>9s} {'集内准确':>9s} {'混合拒绝':>9s} {'白噪拒绝':>9s}")
    rows = []
    for thr in (0.3, 0.4, 0.5, 0.6, 0.7, 0.8):
        keep = inset_maxp >= thr
        r = {"thr": thr,
             "inset_keep": round(float(keep.mean()), 3),
             "inset_acc": round(float(inset_correct[keep].mean()), 3),
             "mix_reject": round(float((mix_maxp < thr).mean()), 3),
             "noise_reject": round(float((noise_maxp < thr).mean()), 3)}
        rows.append(r)
        print(f"{thr:6.2f} {r['inset_keep']:9.3f} {r['inset_acc']:9.3f} "
              f"{r['mix_reject']:9.3f} {r['noise_reject']:9.3f}")
    out["curve"] = rows
    (ROOT / "runs" / "open_set.json").write_text(
        json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print("\n→ runs/open_set.json")


if __name__ == "__main__":
    main()
