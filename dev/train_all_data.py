"""把「所有数据」不加平衡、不加限制地喂给模型，看它偏移成什么样。

数据（全部进训练，不做 cap、不做类别均衡、不做 train/test 划分）：
  ESC-50      2000 条 / 50 类
  UrbanSound8K 8732 条 / 10 类（映射进词表）
  真实录音      6 条 20 分钟 → 5 秒窗，共约 1440 窗 / 5 类
  FSD50K 池    约 7241 条 / 18 类（含 music）

词表用 runs/vocab.json 的 155 类。

观察指标：
  1. 每个来源的 in-sample 准确率
  2. 在 ESC 2000 条（各类数量相等）上的预测分布 —— 看是否被大类吃掉
  3. 最严重的混淆对

用法：python dev/train_all_data.py
"""
from __future__ import annotations

import json
import sys
import time
from collections import Counter, defaultdict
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
US8K = ROOT / "data" / "us8k_wav"
POOL = ROOT / "data" / "pool"
REAL = ROOT / "data" / "data"
CACHE = ROOT / "runs" / "feat_all"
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


def build(feats_fn, items, name: str):
    CACHE.mkdir(parents=True, exist_ok=True)
    f_cache, l_cache = CACHE / f"{name}_F.npy", CACHE / f"{name}_y.npy"
    if f_cache.exists() and l_cache.exists():
        print(f"  复用缓存 {name}")
        return np.load(f_cache), np.load(l_cache)
    t0 = time.time()
    X, Y = [], []
    for i, (path, cls) in enumerate(items):
        w = load_wav(path)
        w = w / (np.abs(w).max() + 1e-9)
        X.append(feats_fn(w))
        Y.append(cls)
        if (i + 1) % 500 == 0:
            print(f"    {name}: {i+1}/{len(items)} ({time.time()-t0:.0f}s)")
    X, Y = np.array(X, dtype=np.float32), np.array(Y)
    np.save(f_cache, X)
    np.save(l_cache, Y)
    print(f"  {name}: {X.shape} ({time.time()-t0:.0f}s)")
    return X, Y


def main() -> None:
    import csv
    vocab = json.loads((ROOT / "runs" / "vocab.json").read_text(encoding="utf-8"))
    classes = vocab["classes"]
    ci = {c: i for i, c in enumerate(classes)}

    rows = list(csv.DictReader(open(ESC / "meta" / "esc50.csv", encoding="utf-8")))
    esc_items = [(ESC / "audio" / r["filename"], ci[r["category"]]) for r in rows]

    us_rows = [json.loads(l) for l in
               (US8K / "labels.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    us_map = {"dog_bark": "dog", "siren": "siren", "car_horn": "car_horn"}
    us_items = [(US8K / r["path"], ci[us_map.get(r["label"], r["label"])])
                for r in us_rows if us_map.get(r["label"], r["label"]) in ci]

    real_items = []
    for f in sorted(REAL.glob("*.wav")):
        cls = FILE2CLASS.get(f.stem)
        if cls not in ci:
            continue
        w = load_wav(f)
        for s in range(0, len(w) - 5 * SR + 1, 5 * SR):
            real_items.append((f, ci[cls], s))     # 切片由 build 前处理，这里用特殊路径

    man = [json.loads(l) for l in
           (POOL / "manifest.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    fsd_seen, fsd_items = set(), []
    for r in man:
        if r["source"] != "fsd50k" or r["path"] in fsd_seen:
            continue
        fsd_seen.add(r["path"])
        if r["class"] in ci:
            fsd_items.append((POOL / r["path"], ci[r["class"]]))

    print(f"条目数：ESC {len(esc_items)} / US8K {len(us_items)} / 真实窗 {len(real_items)} / FSD {len(fsd_items)}")

    ns = load_snn(ESC)
    Net, temporal = ns["Net"], load_temporal(ESC)["temporal_feats"]
    net = make_class(Net)(n_frames=NF, tau_m=20.0, seed=1)

    def feats(w):
        return np.concatenate([net.run(w), temporal(w, n_frames=NF)])

    X_esc, y_esc = build(feats, esc_items, "esc")
    X_us, y_us = build(feats, us_items, "us8k")
    X_fsd, y_fsd = build(feats, fsd_items, "fsd")

    # 真实录音窗（自带切片偏移）
    rf, rl = CACHE / "real_F.npy", CACHE / "real_y.npy"
    if rf.exists():
        X_real, y_real = np.load(rf), np.load(rl)
        print(f"  复用缓存 real {X_real.shape}")
    else:
        t0 = time.time()
        Xr, Yr = [], []
        for f, cls, st in real_items:
            w = load_wav(f)[st:st + 5 * SR]
            w = w / (np.abs(w).max() + 1e-9)
            Xr.append(feats(w))
            Yr.append(cls)
        X_real, y_real = np.array(Xr, dtype=np.float32), np.array(Yr)
        np.save(rf, X_real)
        np.save(rl, y_real)
        print(f"  real: {X_real.shape} ({time.time()-t0:.0f}s)")

    X = np.vstack([X_esc, X_us, X_fsd, X_real])
    y = np.concatenate([y_esc, y_us, y_fsd, y_real])
    src = np.concatenate([np.zeros(len(y_esc)), np.ones(len(y_us)), 2 * np.ones(len(y_fsd)),
                          3 * np.ones(len(y_real))]).astype(int)
    print(f"\n总训练集 {X.shape}，类别数 {len(np.unique(y))}")

    torch.manual_seed(1000)
    mu, sd = X.mean(0), X.std(0) + 1e-6
    A = torch.tensor((X - mu) / sd, dtype=torch.float32)
    Y = torch.zeros((len(y), len(classes)), dtype=torch.float32)
    Y[np.arange(len(y)), y] = 1.0
    yt = torch.tensor(Y)
    model = nn.Linear(X.shape[1], len(classes))
    opt = torch.optim.Adam(model.parameters(), lr=1e-2, weight_decay=1e-3)
    lossf = nn.BCEWithLogitsLoss()
    t0 = time.time()
    for ep in range(300):
        perm = torch.randperm(len(A))
        for i in range(0, len(perm), 256):
            ii = perm[i:i + 256]
            loss = lossf(model(A[ii]), yt[ii])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
        if ep % 100 == 99:
            print(f"  epoch {ep+1} loss {loss.item():.4f} ({time.time()-t0:.0f}s)")
    model.eval()

    with torch.no_grad():
        S = torch.sigmoid(model(A)).numpy()
    pred = S.argmax(1)

    out = {"n_train": int(len(y)), "n_classes_present": int(len(np.unique(y)))}
    names = {0: "esc", 1: "us8k", 2: "fsd", 3: "real"}
    print("\n各来源 in-sample 准确率：")
    for s, nm in names.items():
        m = src == s
        acc = float((pred[m] == y[m]).mean())
        out[f"acc_{nm}"] = round(acc, 4)
        print(f"  {nm:5s} {m.sum():6d} 条  准确率 {acc:.3f}")

    esc_mask = src == 0
    dist = Counter(classes[k] for k in pred[esc_mask])
    print("\nESC 2000 条的预测分布（各类本应各 40 条）：")
    for c, n in dist.most_common(8):
        print(f"  {c:22s} {n:5d} 次")
    out["esc_pred_dist"] = {c: n for c, n in dist.most_common(15)}
    out["esc_n_classes_predicted"] = len(dist)
    print(f"  共预测出 {len(dist)} 个不同的类（真实 50 个）")

    (ROOT / "runs" / "train_all_data.json").write_text(
        json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")

    torch.save({"state_dict": model.state_dict(), "mu": mu, "sd": sd, "classes": classes,
                "config": {"n_frames": NF, "tau_m": 20.0, "field_gain": FIELD},
                "meta": {"stage": "all_data_no_balancing", "n_train": int(len(y))}},
               ROOT / "models" / "all-data-core155.pt")
    print("\n→ models/all-data-core155.pt, runs/train_all_data.json")


if __name__ == "__main__":
    main()
