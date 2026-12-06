"""从「混合预训练」底版出发，加入真实录音 + FSD 可用样本做微调。

微调底版：models/mix-pretrain-core50.pt（纯混合预训练，50 类）

额外数据（全部始终进训练集，测试集仍是 ESC 留出折）：
  真实录音（data/data/*.wav，切成 5 秒片段）
    rain.wav        → rain          150 段
    wave.wav        → sea_waves     100 段
    birds.wav       → chirping_birds 100 段
    crackle.wav     → crackling_fire 100 段
    clock_fast/slow → clock_tick    100 段
  FSD50K（只取弱类可用的）
    Rain/Raindrop→rain 200、Laughter→laughing 200、Train→train 200、
    Tick/Clock→clock_tick 200、Sawing/Drill→hand_saw 150

评估：ESC-50 五折留出，逐类准确率 vs 不加额外的基线。

用法：python dev/finetune_with_extras.py
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from collections import defaultdict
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
POOL = ROOT / "data" / "pool"
REAL = ROOT / "data" / "data"
MODELS = ROOT / "models"
SR = 8000
NF = 40
FIELD = 0.5
SEG = 5 * SR          # 由 --seg-seconds 覆盖

REAL_MAP = {"rain": "rain", "wave": "sea_waves", "birds": "chirping_birds",
            "crackle": "crackling_fire", "clock_fast": "clock_tick", "clock_slow": "clock_tick"}
# 每类补多少由 --per-class 控制（默认 40，与 ESC 每类条数对齐，避免压垮原分布）
FSD_CLASSES = ["rain", "laughing", "train", "clock_tick", "hand_saw"]


def load_wav(p: Path) -> np.ndarray:
    fs, x = wavfile.read(p)
    x = x.astype(np.float32)
    if x.ndim > 1:
        x = x.mean(1)
    if fs != SR:
        g = np.gcd(SR, fs)
        x = resample_poly(x, SR // g, fs // g)
    return x


def norm(w):
    return w / (np.abs(w).max() + 1e-9)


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


def build_extras(classes: list[str], feats_fn, per_class: int):
    rng = np.random.default_rng(1)
    X, Y = [], []
    info = defaultdict(int)
    # 真实录音切片
    for f in sorted(REAL.glob("*.wav")):
        cls = REAL_MAP.get(f.stem)
        if cls is None or cls not in classes:
            continue
        w = load_wav(f)
        n_seg = min(per_class, len(w) // SEG)
        starts = rng.choice(max(1, len(w) // SEG), n_seg, replace=False) * SEG
        for st in starts:
            seg = norm(w[st:st + SEG])
            if len(seg) < SEG:
                continue
            X.append(feats_fn(seg))
            lab = np.zeros(len(classes), dtype=np.float32)
            lab[classes.index(cls)] = 1.0
            Y.append(lab)
            info[f"real:{cls}"] += 1
    # FSD 片段
    man = [json.loads(l) for l in
           (POOL / "manifest.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    by_cls = defaultdict(list)
    for r in man:
        if r["source"] == "fsd50k" and r["class"] in classes:
            by_cls[r["class"]].append(POOL / r["path"])
    for cls in FSD_CLASSES:
        n = per_class
        cand = sorted(set(by_cls.get(cls, [])))
        rng.shuffle(cand)
        for p in cand[:n]:
            w = norm(load_wav(p))
            X.append(feats_fn(w))
            lab = np.zeros(len(classes), dtype=np.float32)
            lab[classes.index(cls)] = 1.0
            Y.append(lab)
            info[f"fsd:{cls}"] += 1
    return np.array(X), np.array(Y), dict(info)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=60)
    ap.add_argument("--lr", type=float, default=5e-4)
    ap.add_argument("--per-class", type=int, default=40, dest="per_class")
    ap.add_argument("--seg-seconds", type=float, default=5.0, dest="seg_seconds")
    args = ap.parse_args()

    import csv
    rows = list(csv.DictReader(open(ESC / "meta" / "esc50.csv", encoding="utf-8")))
    classes = sorted({r["category"] for r in rows})
    ci = {c: i for i, c in enumerate(classes)}
    by = defaultdict(list)
    for r in rows:
        by[r["category"]].append(ESC / "audio" / r["filename"])
    # 注意：缓存特征是按「类名排序 → 每类按文件名」排列的，标签必须同序
    y = np.array([ci[c] for c in classes for _ in by[c]])

    F = np.load(ROOT / "runs" / "feat_core50.npz")["F"]
    print(f"ESC 特征 {F.shape}")

    ckpt = torch.load(MODELS / "mix-pretrain-core50.pt", map_location="cpu", weights_only=False)
    assert ckpt["classes"] == classes, "类别顺序不一致"
    print(f"预训练底版：{ckpt['meta']}")

    ns = load_snn(ESC)
    Net, temporal = ns["Net"], load_temporal(ESC)["temporal_feats"]
    net = make_class(Net)(n_frames=NF, tau_m=20.0, seed=1)
    feats_fn = lambda w: np.concatenate([net.run(w), temporal(w, n_frames=NF)])  # noqa: E731

    global SEG
    SEG = int(args.seg_seconds * SR)
    print(f"真实录音切片长度 {args.seg_seconds} 秒")
    cache = ROOT / "runs" / f"feat_extras_{int(args.seg_seconds)}s.npz"
    if cache.exists():
        d = np.load(cache)
        X_extra, Y_extra = d["X"], d["Y"]
        info = json.loads(str(d["info"]))
        print(f"复用额外数据特征 {X_extra.shape}")
    else:
        t0 = time.time()
        X_extra, Y_extra, info = build_extras(classes, feats_fn, args.per_class)
        np.savez_compressed(cache, X=X_extra, Y=Y_extra, info=json.dumps(info, ensure_ascii=False))
        print(f"额外数据 {X_extra.shape} ({time.time()-t0:.0f}s) {info}")

    idx = np.random.default_rng(42).permutation(len(y))
    parts = np.array_split(idx, 5)

    def finetune(Ftr, Ytr, ref=None, epochs=args.epochs, lr=args.lr, seed=0):
        np.random.seed(1000 + seed)
        m = nn.Linear(F.shape[1], len(classes))
        m.load_state_dict(ckpt["state_dict"])
        R = Ftr if ref is None else ref
        mu, sd = R.mean(0), R.std(0) + 1e-6      # 只用参考集（ESC 训练折）算标准化
        A = torch.tensor((Ftr - mu) / sd, dtype=torch.float32)
        yt = torch.tensor(Ytr, dtype=torch.float32)
        opt = torch.optim.Adam(m.parameters(), lr=lr, weight_decay=1e-3)
        lossf = nn.BCEWithLogitsLoss()
        # 类别均衡采样：额外数据集中在那几类，按类频次反比加权，避免压垮其余类
        lab_cls = Ytr.argmax(1)
        cnt = np.bincount(lab_cls, minlength=len(classes)).astype(np.float64)
        w = 1.0 / np.maximum(cnt[lab_cls], 1)
        w = w / w.sum()
        for _ in range(epochs):
            perm = torch.from_numpy(np.random.choice(len(A), size=len(A), replace=True, p=w))  # 见下：已固定种子
            for i in range(0, len(perm), 128):
                ii = perm[i:i + 128]
                loss = lossf(m(A[ii]), yt[ii])
                opt.zero_grad(set_to_none=True)
                loss.backward()
                opt.step()
        return m, mu, sd

    def predict(m, mu, sd, Fx):
        m.eval()
        with torch.no_grad():
            return torch.sigmoid(m(torch.tensor((Fx - mu) / sd,
                                                dtype=torch.float32))).argmax(1).numpy()

    Y1 = np.eye(len(classes), dtype=np.float32)[y]
    accs, per = [], np.zeros(len(classes))
    for f in range(5):
        tr, te = np.concatenate([parts[j] for j in range(5) if j != f]), parts[f]
        Ftr = np.vstack([F[tr], X_extra])
        Ytr = np.vstack([Y1[tr], Y_extra])
        m, mu, sd = finetune(Ftr, Ytr, ref=F[tr], seed=f)
        pr = predict(m, mu, sd, F[te])
        from collections import Counter as _C
        top = _C(pr).most_common(3)
        print(f"    pred top: " + ", ".join(f"{classes[k]}={v}" for k, v in top))
        accs.append(float(np.mean(pr == y[te])))
        for c in range(len(classes)):
            msk = y[te] == c
            if msk.sum():
                per[c] += np.mean(pr[msk] == c) / 5
        print(f"  fold {f}: {accs[-1]:.3f}")

    base = json.loads((ROOT / "runs" / "m2s_core50_perclass.json").read_text(encoding="utf-8"))
    base_pc = base["per_class"]

    print(f"\n带额外数据：{np.mean(accs):.3f} ± {np.std(accs):.3f}"
          f"（基线 {base['cv_single_acc']:.3f}）")
    print(f"{'类':22s} {'基线':>6s} {'加数据':>7s} {'Δ':>7s}")
    rows_delta = []
    for c in classes:
        b, a = base_pc[c], per[ci[c]]
        rows_delta.append((c, b, round(float(a), 3), round(float(a) - b, 3)))
    for c, b, a, d in sorted(rows_delta, key=lambda t: t[3])[:15]:
        print(f"{c:22s} {b:6.2f} {a:7.2f} {d:+7.2f}")
    print("… 提升最多的：")
    for c, b, a, d in sorted(rows_delta, key=lambda t: -t[3])[:8]:
        print(f"{c:22s} {b:6.2f} {a:7.2f} {d:+7.2f}")

    # 最终模型：全量 ESC + 额外数据
    m, mu, sd = finetune(np.vstack([F, X_extra]), np.vstack([Y1, Y_extra]), ref=F)
    out = MODELS / "m2s-core50-extras.pt"
    torch.save({"state_dict": m.state_dict(), "mu": mu, "sd": sd, "classes": classes,
                "config": {"n_frames": NF, "tau_m": 20.0, "field_gain": FIELD,
                           "n_classes": len(classes)},
                "meta": {"stage": "mixture_pretrain_then_single_finetune_with_extras",
                         "extras": info, "cv_single_acc": round(float(np.mean(accs)), 4),
                         "base_cv_single_acc": base["cv_single_acc"]}}, out)
    print(f"\n已存档 → {out}")
    (ROOT / "runs" / "finetune_extras.json").write_text(json.dumps({
        "cv_single_acc": round(float(np.mean(accs)), 4), "cv_std": round(float(np.std(accs)), 4),
        "base_cv_single_acc": base["cv_single_acc"], "extras": info,
        "per_class": {c: {"base": b, "with_extras": a, "delta": d} for c, b, a, d in rows_delta},
    }, ensure_ascii=False, indent=2), encoding="utf-8")
    print("→ runs/finetune_extras.json")


if __name__ == "__main__":
    main()
