"""用混合样本训练，对混合测试有什么影响？

三种训练集（读出层都是线性多标签探针，测试集完全相同）：
  A single_only       只有 ESC 单标签
  B with_synth        单标签 + 合成混合（每条训练样本合成 1 个，K∈1..3）
  C synth_plus_fsd    单标签 + 合成混合 + 640 条 FSD 多标签

测试：1/2/3/4 声源混合在一起（各 100 条），用四种决策规则评估。

用法：python dev/exp_mixture_training.py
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
SR = 8000
CLASSES = ["dog", "rain", "sea_waves", "crying_baby", "clock_tick",
           "sneezing", "rooster", "crackling_fire", "chirping_birds", "thunderstorm"]
FSD2ESC = {
    "Dog": "dog", "Rain": "rain", "Raindrop": "rain",
    "Waves_and_surf": "sea_waves", "Ocean": "sea_waves",
    "Crying_and_sobbing": "crying_baby",
    "Clock": "clock_tick", "Tick": "clock_tick", "Tick-tock": "clock_tick",
    "Sneeze": "sneezing", "Chicken_and_rooster": "rooster", "Crow": "rooster",
    "Crackle": "crackling_fire", "Fire": "crackling_fire",
    "Chirp_and_tweet": "chirping_birds",
    "Bird_vocalization_and_bird_call_and_bird_song": "chirping_birds",
    "Thunder": "thunderstorm", "Thunderstorm": "thunderstorm",
}
FIELD = 0.5


def load_wav(p: Path) -> np.ndarray:
    fs, x = wavfile.read(p)
    x = x.astype(np.float32)
    if x.ndim > 1:
        x = x.mean(1)
    if fs != SR:
        g = np.gcd(SR, fs)
        x = resample_poly(x, SR // g, fs // g)
    return x / (np.abs(x).max() + 1e-9)


def mix(wavs):
    n = max(len(w) for w in wavs)
    out = np.zeros(n, dtype=np.float32)
    for w in wavs:
        w = w[:n]
        out[: len(w)] += w / (np.sqrt(np.mean(w ** 2)) + 1e-9)
    return out / (np.abs(out).max() + 1e-9)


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


def train_probe(F, Y, epochs=300):
    torch.manual_seed(1000)
    mu, sd = F.mean(0), F.std(0) + 1e-6
    A = torch.tensor((F - mu) / sd, dtype=torch.float32)
    yt = torch.tensor(Y, dtype=torch.float32)
    model = nn.Linear(A.shape[1], Y.shape[1])
    opt = torch.optim.Adam(model.parameters(), lr=1e-2, weight_decay=1e-3)
    lossf = nn.BCEWithLogitsLoss()
    for _ in range(epochs):
        perm = torch.randperm(len(A))
        for i in range(0, len(perm), 128):
            ii = perm[i:i + 128]
            loss = lossf(model(A[ii]), yt[ii])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
    model.eval()
    return model, mu, sd


def apply_rule(S, rule):
    n = len(S)
    P = np.zeros((n, S.shape[1]), dtype=bool)
    if rule == "argmax":
        P[np.arange(n), S.argmax(1)] = True
    elif rule == "top2":
        for i in range(n):
            P[i, np.argsort(-S[i])[:2]] = True
    elif rule == "thr0.3":
        P = S > 0.3
        e = P.sum(1) == 0
        P[e, S[e].argmax(1)] = True
    elif rule == "rel0.6":
        P = S >= 0.6 * S.max(1, keepdims=True)
    return P


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=1)
    args = ap.parse_args()

    import csv
    rows = list(csv.DictReader(open(ESC / "meta" / "esc50.csv", encoding="utf-8")))
    esc = {c: [ESC / "audio" / r["filename"] for r in rows if r["category"] == c]
           for c in CLASSES}
    W = [load_wav(p) for c in CLASSES for p in esc[c]]
    y = np.array([i for i, c in enumerate(CLASSES) for _ in esc[c]])

    man = [json.loads(l) for l in
           (POOL / "manifest.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    info, rel = {}, {}
    for r in man:
        if r["source"] != "fsd50k":
            continue
        k = Path(r["path"]).name
        rel.setdefault(k, r["path"])
        info.setdefault(k, set())
        info[k] |= {FSD2ESC[l] for l in r["orig_labels"] if l in FSD2ESC}
    seen, picks = set(), []
    for c in CLASSES:
        cc = sorted(k for k, v in info.items() if c in v and k not in seen)[:64]
        picks += cc
        seen |= set(cc)

    ns = load_snn(ESC)
    Net, temporal = ns["Net"], load_temporal(ESC)["temporal_feats"]
    net = make_class(Net)(n_frames=40, tau_m=20.0, seed=args.seed)

    def feats(w):
        return np.concatenate([net.run(w), temporal(w, n_frames=40)])

    t0 = time.time()
    F_esc = np.array([feats(w) for w in W])
    F_fsd = np.array([feats(load_wav(POOL / rel[k])) for k in picks])
    Y_fsd = np.zeros((len(picks), len(CLASSES)), dtype=np.float32)
    for i, k in enumerate(picks):
        for c in info[k]:
            Y_fsd[i, CLASSES.index(c)] = 1.0
    print(f"基础特征完成 ({time.time()-t0:.0f}s)")

    idx = np.random.default_rng(42).permutation(len(W))
    parts = np.array_split(idx, 5)
    rng = np.random.default_rng(0)
    Y1 = np.eye(len(CLASSES), dtype=np.float32)[y]

    configs = ("single_only", "with_synth", "synth_plus_fsd")
    results = {c: defaultdict(list) for c in configs}
    per_k = {c: defaultdict(lambda: defaultdict(list)) for c in configs}

    for f in range(5):
        tr = np.concatenate([parts[j] for j in range(5) if j != f])
        te = parts[f]
        tr_pool = defaultdict(list)
        for i in tr:
            tr_pool[y[i]].append(W[i])
        te_pool = defaultdict(list)
        for i in te:
            te_pool[y[i]].append(W[i])

        # 合成训练混合（每折一次）
        trM, trY = [], []
        for _ in tr:
            K = int(rng.integers(1, 4))
            cs = rng.choice(len(CLASSES), K, replace=False)
            trM.append(mix([tr_pool[c][rng.integers(len(tr_pool[c]))] for c in cs]) if K > 1
                       else tr_pool[cs[0]][rng.integers(len(tr_pool[cs[0]]))])
            lab = np.zeros(len(CLASSES), dtype=np.float32)
            lab[cs] = 1.0
            trY.append(lab)
        F_syn = np.array([feats(w) for w in trM])
        Y_syn = np.array(trY)

        # 测试混合（各 K 100 条）
        Mw, Tm, Ks = [], [], []
        for K in (1, 2, 3, 4):
            for _ in range(100):
                cs = rng.choice(len(CLASSES), K, replace=False)
                ws = [te_pool[c][rng.integers(len(te_pool[c]))] for c in cs]
                Mw.append(ws[0] if K == 1 else mix(ws))
                lab = np.zeros(len(CLASSES), dtype=bool)
                lab[cs] = True
                Tm.append(lab)
                Ks.append(K)
        Fte = np.array([feats(w) for w in Mw])
        Tm = np.array(Tm)
        Ks = np.array(Ks)

        for cfg in configs:
            Ftr, Ytr = F_esc[tr], Y1[tr]
            if cfg in ("with_synth", "synth_plus_fsd"):
                Ftr = np.vstack([Ftr, F_syn])
                Ytr = np.vstack([Ytr, Y_syn])
            if cfg == "synth_plus_fsd":
                Ftr = np.vstack([Ftr, F_fsd])
                Ytr = np.vstack([Ytr, Y_fsd])
            model, mu, sd = train_probe(Ftr, Ytr)
            with torch.no_grad():
                S = torch.sigmoid(model(torch.tensor((Fte - mu) / sd,
                                                     dtype=torch.float32))).numpy()
            for rule in ("argmax", "top2", "thr0.3", "rel0.6"):
                P = apply_rule(S, rule)
                exact = np.mean([np.array_equal(p, t) for p, t in zip(P, Tm)])
                at1 = np.mean([(p & t).any() for p, t in zip(P, Tm)])
                tp = (P & Tm).sum()
                fp = (P & ~Tm).sum()
                fn = (~P & Tm).sum()
                f1 = 2 * tp / max(2 * tp + fp + fn, 1)
                results[cfg][rule].append((exact, at1, f1))
                for K in (1, 2, 3, 4):
                    m = Ks == K
                    per_k[cfg][rule][K].append(np.mean([np.array_equal(p, t)
                                                        for p, t in zip(P[m], Tm[m])]))
        print(f"  fold {f} ({time.time()-t0:.0f}s)")

    out = {}
    print(f"\n{'配置':16s} {'规则':8s} {'全对':>6s} {'至少一个':>8s} {'F1':>6s}")
    for cfg in configs:
        out[cfg] = {}
        for rule in ("argmax", "top2", "thr0.3", "rel0.6"):
            e, a, f1 = (np.mean(x) for x in zip(*results[cfg][rule]))
            out[cfg][rule] = {"exact": round(float(e), 4), "at_least_one": round(float(a), 4),
                              "f1": round(float(f1), 4),
                              "per_k_exact": {str(K): round(float(np.mean(v)), 3)
                                              for K, v in per_k[cfg][rule].items()}}
            print(f"{cfg:16s} {rule:8s} {e:6.3f} {a:8.3f} {f1:6.3f}")

    (ROOT / "runs" / "mixture_training.json").write_text(
        json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print("\n→ runs/mixture_training.json")


if __name__ == "__main__":
    main()
