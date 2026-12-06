"""用真实新音频做持续学习：新类（沸腾）+ 已知类加强（麦田风声→wind）。

数据：
  data/boiling_8k.wav  沸腾声（ESC-50 里没有）→ 新类 51
  data/wheat_8k.wav    风吹麦田（wind + 沙沙声）→ 并入已有的 wind 类

协议（冻结主干 + 特征回放，与 v22 一致）：
  每个文件取 200 个 5 秒块：前 100 训练、后 100 测试（防样本内）
  ESC 部分沿用每类前 30 训练 / 后 10 测试

三个实验：
  A 新类：沸腾用 N 条（5/10/20）加入，回放 ESC → 沸腾召回 + ESC 保持率
  B 加强：麦田用 N 条（20/50/100）标成 wind 加入 → wind/rain/整体 变化
  C 对照：不加任何新数据

用法：python dev/exp_real_new_audio.py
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
from official_eval import load_esc  # noqa: E402
from new_audio_predict import ModelV21  # noqa: E402
from scipy.io import wavfile  # noqa: E402

SR = 8000
CHUNKS_PER_FILE = 200


def load_chunks(path, n=CHUNKS_PER_FILE, sec=5.0):
    fs, x = wavfile.read(path)
    x = x.astype(np.float32)
    if x.ndim > 1:
        x = x.mean(1)
    if x.dtype.kind in "iu":
        x = x / (np.iinfo(x.dtype).max + 1e-9)
    m = int(sec * SR)
    k = min(n, len(x) // m)
    return [x[i * m:(i + 1) * m] for i in range(k)]


def main() -> None:
    classes, y, fold_of = load_esc()
    nC = len(classes)
    mv = ModelV21()

    cache = ROOT / "runs" / "real_audio_emb.npz"
    if cache.exists():
        d = np.load(cache)
        Eb, Ew = d["boiling"], d["wheat"]
        print(f"复用嵌入 boiling {Eb.shape} / wheat {Ew.shape}")
    else:
        t0 = time.time()
        Eb, Ew = [], []
        for i, w in enumerate(load_chunks(ROOT / "data" / "boiling_8k.wav")):
            Eb.append(mv.embed(w)[1])
            if (i + 1) % 50 == 0:
                print(f"  boiling {i+1} ({time.time()-t0:.0f}s)", flush=True)
        for i, w in enumerate(load_chunks(ROOT / "data" / "wheat_8k.wav")):
            Ew.append(mv.embed(w)[1])
            if (i + 1) % 50 == 0:
                print(f"  wheat {i+1} ({time.time()-t0:.0f}s)", flush=True)
        Eb, Ew = np.array(Eb, dtype=np.float32), np.array(Ew, dtype=np.float32)
        np.savez_compressed(cache, boiling=Eb, wheat=Ew)
        print(f"嵌入完成 {Eb.shape}/{Ew.shape} ({time.time()-t0:.0f}s)")

    # ESC 嵌入
    Zesc = np.load(ROOT / "runs" / "continual_emb.npz")["F"].astype(np.float32)
    mu, sd = Zesc.mean(0), Zesc.std(0) + 1e-6
    Zesc = (Zesc - mu) / sd
    Eb = (Eb - mu) / sd
    Ew = (Ew - mu) / sd

    esc_tr = np.concatenate([np.where(y == c)[0][:30] for c in range(nC)])
    esc_te = np.concatenate([np.where(y == c)[0][30:] for c in range(nC)])

    wind_c = classes.index("wind")
    rain_c = classes.index("rain")

    def fit(Ztr, ytr, n_out, seed=0, epochs=80):
        torch.manual_seed(seed)
        m = nn.Sequential(nn.Linear(Ztr.shape[1], 256), nn.ReLU(), nn.Dropout(0.2),
                          nn.Linear(256, n_out))
        opt = torch.optim.Adam(m.parameters(), lr=1e-3, weight_decay=1e-4)
        sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
        lf = nn.CrossEntropyLoss()
        Xt, yt = torch.tensor(Ztr), torch.tensor(ytr)
        for ep in range(epochs):
            perm = torch.randperm(len(Xt))
            for i in range(0, len(perm), 128):
                ii = perm[i:i + 128]
                loss = lf(m(Xt[ii]), yt[ii])
                opt.zero_grad(set_to_none=True)
                loss.backward()
                opt.step()
            sch.step()
        m.eval()
        return m

    def acc(m, Z, yy, mask=None):
        idx = np.arange(len(Z)) if mask is None else np.where(mask)[0]
        with torch.no_grad():
            pr = m(torch.tensor(Z[idx])).argmax(1).numpy()
        return float(np.mean(pr == yy[idx])), pr

    out = {}
    # ---------- C 对照 ----------
    m0 = fit(Zesc[esc_tr], y[esc_tr], nC, seed=1)
    a0, _ = acc(m0, Zesc[esc_te], y[esc_te])
    _, p_bl = acc(m0, Eb, np.full(len(Eb), -1))
    _, p_wh = acc(m0, Ew, np.full(len(Ew), -1))
    vec_b = np.bincount(p_bl, minlength=nC)
    vec_w = np.bincount(p_wh, minlength=nC)
    out["baseline"] = {"esc_acc": round(a0, 4),
                       "boiling_top": classes[int(vec_b.argmax())],
                       "boiling_share": round(float(vec_b.max() / len(Eb)), 3),
                       "wheat_top": classes[int(vec_w.argmax())],
                       "wheat_share": round(float(vec_w.max() / len(Ew)), 3)}
    print(f"[对照] ESC {a0:.3f} | 沸腾→{classes[int(vec_b.argmax())]} {vec_b.max()/len(Eb):.0%} "
          f"| 麦田→{classes[int(vec_w.argmax())]} {vec_w.max()/len(Ew):.0%}")

    # ---------- A 新类（沸腾）----------
    for nshot in (5, 10, 20):
        Ztr = np.vstack([Zesc[esc_tr], Eb[:nshot]])
        ytr = np.concatenate([y[esc_tr], np.full(nshot, nC)])
        m = fit(Ztr, ytr, nC + 1, seed=2)
        esc_a, _ = acc(m, Zesc[esc_te], y[esc_te])
        with torch.no_grad():
            pr_new = m(torch.tensor(Eb[100:])).argmax(1).numpy()     # 后 100 条做测试
        boil_recall = float(np.mean(pr_new == nC))
        out[f"new_class_{nshot}shot"] = {"esc_acc": round(esc_a, 4),
                                         "boiling_recall": round(boil_recall, 3),
                                         "esc_drop": round(a0 - esc_a, 4)}
        print(f"[新类 {nshot} shot] ESC {esc_a:.3f}（掉 {a0-esc_a:+.3f}）  沸腾召回 {boil_recall:.3f}")

    # ---------- B 已知类加强（麦田→wind）----------
    for nfile in (20, 50, 100):
        Ztr = np.vstack([Zesc[esc_tr], Ew[:nfile]])
        ytr = np.concatenate([y[esc_tr], np.full(nfile, wind_c)])
        m = fit(Ztr, ytr, nC, seed=3)
        esc_a, _ = acc(m, Zesc[esc_te], y[esc_te])
        wind_a, _ = acc(m, Zesc[esc_te], y[esc_te], mask=(y[esc_te] == wind_c))
        rain_a, _ = acc(m, Zesc[esc_te], y[esc_te], mask=(y[esc_te] == rain_c))
        with torch.no_grad():
            pr_w = m(torch.tensor(Ew[100:])).argmax(1).numpy()
        wheat_as_wind = float(np.mean(pr_w == wind_c))
        out[f"reinforce_{nfile}"] = {"esc_acc": round(esc_a, 4), "wind_acc": round(wind_a, 4),
                                     "rain_acc": round(rain_a, 4),
                                     "wheat_as_wind": round(wheat_as_wind, 3)}
        print(f"[加强 {nfile}] ESC {esc_a:.3f}  wind {wind_a:.3f}  rain {rain_a:.3f}  "
              f"麦田判成 wind {wheat_as_wind:.0%}")

    # 基线里的 wind/rain
    w0, _ = acc(m0, Zesc[esc_te], y[esc_te], mask=(y[esc_te] == wind_c))
    r0, _ = acc(m0, Zesc[esc_te], y[esc_te], mask=(y[esc_te] == rain_c))
    out["baseline"]["wind_acc"] = round(w0, 4)
    out["baseline"]["rain_acc"] = round(r0, 4)
    print(f"[对照] wind {w0:.3f}  rain {r0:.3f}")

    (ROOT / "runs" / "real_new_audio.json").write_text(
        json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print("\n→ runs/real_new_audio.json")


if __name__ == "__main__":
    main()
