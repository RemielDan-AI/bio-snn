"""多标签持续学习工具（v3）：从新音频学习，支持「阵风自动挖掘」。

用法：
  # 重置 / 查看
  python dev/learn_new_audio.py --reset
  python dev/learn_new_audio.py --list

  # 学新类（单标签）
  python dev/learn_new_audio.py --file data/wheat2_8k.wav --labels 草木沙沙 --shots 10

  # 混合样本（多标签）
  python dev/learn_new_audio.py --file data/bigwind_8k.wav --labels wind,rain --shots 10

  # ★ 阵风挖掘：自动挑低频强的块，标成 {wind, 环境类}，并配等量普通块
  python dev/learn_new_audio.py --gust-from data/reeds_8k.wav --env-class 水边草木 --shots 30

  # 预测
  python dev/learn_new_audio.py --predict data/bigwind_8k.wav --chunks 3 --rel 0.9

要点：
  头部 = sigmoid（BCE），标签多热；rel = 相对阈值（p ≥ rel × 最大概率）
  阵风块必须标成 {wind, 环境类} 两个标签——只标 wind 会把同源普通块一起带偏
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from scipy.signal import butter, filtfilt

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "dev"))
from official_eval import load_esc  # noqa: E402
from new_audio_predict import ModelV21  # noqa: E402
from scipy.io import wavfile  # noqa: E402

BUFFER = ROOT / "runs" / "continual_buffer_ml.npz"
HEAD = ROOT / "models" / "head-multilabel.pt"
SR = 8000
POS_W = 20.0


def load_wav8k(path):
    from scipy.signal import resample_poly
    fs, x = wavfile.read(path)
    x = x.astype(np.float32)
    if x.ndim > 1:
        x = x.mean(1)
    if x.dtype.kind in "iu":
        x = x / (np.iinfo(x.dtype).max + 1e-9)
    if fs != SR:
        g = np.gcd(SR, int(fs))
        x = resample_poly(x, SR // g, int(fs) // g).astype(np.float32)
    return x


def chunks(x, sec=5.0):
    m = int(sec * SR)
    return [x[i * m:(i + 1) * m] for i in range(len(x) // m)]


def low_share(c):
    """该块低频（50–400 Hz）能量占比，用于挑「阵风」块。"""
    c = c / (np.abs(c).max() + 1e-9)
    e = []
    for lo, hi in ((50, 400), (400, 1500), (1600, 3200)):
        b, a = butter(2, [max(20, lo) / (SR / 2), min(hi, SR / 2 - 1) / (SR / 2)], btype="band")
        e.append((filtfilt(b, a, c) ** 2).mean())
    e = np.array(e) + 1e-12
    return float(e[0] / e.sum())


def load_buffer():
    if BUFFER.exists():
        d = np.load(BUFFER, allow_pickle=True)
        return (d["Z"].astype(np.float32), d["Y"].astype(np.float32),
                list(d["labels"]), d["mu"].astype(np.float32), d["sd"].astype(np.float32))
    classes, y, _ = load_esc()
    F = np.load(ROOT / "runs" / "esc_emb_v21.npz")["Z"].astype(np.float32)
    mu, sd = F.mean(0), F.std(0) + 1e-6
    tr = np.concatenate([np.where(y == c)[0][:30] for c in range(len(classes))])
    Y = np.zeros((len(tr), len(classes)), dtype=np.float32)
    Y[np.arange(len(tr)), y[tr]] = 1.0
    return F[tr], Y, list(classes), mu.astype(np.float32), sd.astype(np.float32)


def fit(Z, Y, n_out, seed=0, epochs=100):
    torch.manual_seed(seed)
    m = nn.Sequential(nn.Linear(Z.shape[1], 256), nn.ReLU(), nn.Dropout(0.2), nn.Linear(256, n_out))
    opt = torch.optim.Adam(m.parameters(), lr=1e-3, weight_decay=1e-4)
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    lf = nn.BCEWithLogitsLoss(pos_weight=torch.tensor([POS_W] * n_out))
    Xt, Yt = torch.tensor(Z), torch.tensor(Y)
    for ep in range(epochs):
        perm = torch.randperm(len(Xt))
        for i in range(0, len(perm), 128):
            ii = perm[i:i + 128]
            loss = lf(m(Xt[ii]), Yt[ii])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
        sch.step()
    m.eval()
    return m


def ensure_cols(Yb, labels, want):
    for w in want:
        if w not in labels:
            labels.append(w)
            Yb = np.hstack([Yb, np.zeros((len(Yb), 1), dtype=np.float32)])
    return Yb


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--file")
    ap.add_argument("--labels", help="逗号分隔，可多个：wind,rain")
    ap.add_argument("--label", help="（兼容旧参数）单个标签")
    ap.add_argument("--shots", type=int, default=10)
    ap.add_argument("--list", action="store_true")
    ap.add_argument("--reset", action="store_true")
    ap.add_argument("--predict")
    ap.add_argument("--chunks", type=int, default=3)
    ap.add_argument("--rel", type=float, default=0.9)
    ap.add_argument("--gust-from", help="从这个文件自动挑阵风块，标 {wind, --env-class}")
    ap.add_argument("--env-class", help="阵风块所在环境的类名")
    ap.add_argument("--gust-thr", type=float, default=0.55, help="低频占比阈值（默认 0.55）")
    a = ap.parse_args()

    if a.reset:
        BUFFER.unlink(missing_ok=True)
        HEAD.unlink(missing_ok=True)
        print("已清空缓存与头部，回到 50 类基线")
        return

    Zb, Yb, labels, mu, sd = load_buffer()

    if a.list:
        names = [labels[c] for c in range(len(labels))]
        cnt = {names[c]: int(Yb[:, c].sum()) for c in range(len(labels))}
        print(f"缓存 {len(Zb)} 条 / {len(labels)} 类")
        print({k: v for k, v in cnt.items() if v})
        return

    if a.predict:
        if not HEAD.exists():
            ap.error("还没有头部，先学一个类")
        d = torch.load(HEAD, map_location="cpu", weights_only=False)
        net, labels_p = d["net"], d["labels"]
        mv = ModelV21()
        for i, c in enumerate(chunks(load_wav8k(a.predict))[: a.chunks]):
            _, emb = mv.embed(c)
            e = (emb - d["mu"]) / (d["sd"] + 1e-6)
            with torch.no_grad():
                p = torch.sigmoid(net(torch.tensor(e[None], dtype=torch.float32)))[0].numpy()
            keep = np.where(p >= a.rel * p.max())[0]
            out = [(labels_p[j], round(float(p[j]), 3)) for j in keep[np.argsort(-p[keep])]]
            print(f"块{i}: {out}")
        return

    mv = ModelV21()

    # ---------- 阵风挖掘 ----------
    if a.gust_from:
        if not a.env_class:
            ap.error("--gust-from 需要同时给 --env-class")
        fn = a.gust_from
        cs = chunks(load_wav8k(fn))
        shares = [low_share(c) for c in cs]
        gust = [c for c, s in zip(cs, shares) if s >= a.gust_thr][: a.shots]
        normal = [c for c, s in zip(cs, shares) if 0.15 <= s < 0.30][: a.shots]
        print(f"{fn}: 阵风块 {len(gust)}（低频≥{a.gust_thr:.0%}）、普通块 {len(normal)}")
        if not gust:
            print("没有达到阈值的块，试试降低 --gust-thr")
            return
        Yb = ensure_cols(Yb, labels, ["wind", a.env_class])
        wind_id, env_id = labels.index("wind"), labels.index(a.env_class)
        t0 = time.time()
        Zg = np.stack([mv.embed(c)[1] for c in gust]).astype(np.float32)
        Yg = np.zeros((len(Zg), len(labels)), dtype=np.float32)
        Yg[:, wind_id] = 1.0
        Yg[:, env_id] = 1.0            # ← 阵风 = wind + 环境类
        parts_Z, parts_Y = [Zb, Zg], [Yb, Yg]
        if normal:
            Zn_ = np.stack([mv.embed(c)[1] for c in normal]).astype(np.float32)
            Yn = np.zeros((len(Zn_), len(labels)), dtype=np.float32)
            Yn[:, env_id] = 1.0        # ← 普通块只需环境类
            parts_Z.append(Zn_)
            parts_Y.append(Yn)
        Z, Y = np.vstack(parts_Z), np.vstack(parts_Y)
        t1 = time.time()
        np.savez_compressed(BUFFER, Z=Z, Y=Y, labels=np.array(labels, dtype=object), mu=mu, sd=sd)
        net = fit((Z - mu) / sd, Y, len(labels), seed=len(labels))
        torch.save({"net": net, "labels": labels, "mu": mu, "sd": sd, "multilabel": True}, HEAD)
        print(f"阵风块 → {{wind, {a.env_class}}}，普通块 → {{{a.env_class}}}")
        print(f"缓存 {len(Z)} 条 / {len(labels)} 类；嵌入 {t1-t0:.0f}s + 训练 {time.time()-t1:.1f}s")
        print("提示：候选块最好人工听一遍再决定是否保留")
        return

    # ---------- 普通学习 ----------
    if not a.file:
        ap.error("需要 --file / --gust-from / --predict / --list 之一")
    lab_str = a.labels or a.label
    if not lab_str:
        ap.error("需要 --labels（可用逗号分隔多个）")
    want = [s.strip() for s in lab_str.split(",") if s.strip()]
    all_cs = chunks(load_wav8k(a.file))
    mid = len(all_cs) // 3
    cs = all_cs[mid: mid + a.shots] or all_cs[: a.shots]
    t0 = time.time()
    embs = np.stack([mv.embed(c)[1] for c in cs]).astype(np.float32)
    print(f"{a.file}: {len(cs)} 块嵌入 {time.time()-t0:.0f}s")

    Yb = ensure_cols(Yb, labels, want)
    ids = [labels.index(w) for w in want]
    Y_new = np.zeros((len(embs), len(labels)), dtype=np.float32)
    Y_new[:, ids] = 1.0
    Z = np.vstack([Zb, embs])
    Y = np.vstack([Yb, Y_new])
    np.savez_compressed(BUFFER, Z=Z, Y=Y, labels=np.array(labels, dtype=object), mu=mu, sd=sd)
    t0 = time.time()
    net = fit((Z - mu) / sd, Y, len(labels), seed=len(labels))
    torch.save({"net": net, "labels": labels, "mu": mu, "sd": sd, "multilabel": True}, HEAD)
    print(f"标签 {want} → 头部重训 {time.time()-t0:.1f}s，共 {len(Z)} 条 / {len(labels)} 类")


if __name__ == "__main__":
    main()
