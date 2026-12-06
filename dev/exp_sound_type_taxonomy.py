"""验证「声音类型分区」这个假设：先从统计量看 ESC-50 的 50 类能不能按类型分开。

五个类型（按你的描述）：
  周期性   periodic   ：自相关有稳定峰（秒针、引擎、鸟鸣）
  持续噪声 stationary ：谱平坦、包络平稳（雨、海浪、风、吸尘器）
  突发     transient  ：峰值因子高、包络稀疏（玻璃碎、敲门、喷嚏）
  渐变环境 slow_env   ：包络缓慢起伏（火车、飞机、直升机）
  人声     speech     ：有基频谐波结构（笑声、婴儿哭、拍手）

每个片段算 6 个统计量：
  crest      峰值因子 max|x| / rms
  flatness   谱平坦度（几何均值/算术均值）
  kurt       包络峰度（突发性）
  ac_peak    自相关峰（周期/谐波强度）
  mod_depth  慢包络调制深度（缓慢变化）
  f0_strength 80–400 Hz 基频处的自相关强度（人声/谐波）

然后：
  1) 看每类的 6 维统计量（类内一致性）
  2) 用规则把类映射到 5 类，统计分布
  3) 用混淆矩阵检验「同类型内部是否更容易混淆」

用法：python dev/exp_sound_type_taxonomy.py
"""
from __future__ import annotations

import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "dev"))
from official_eval import load_esc  # noqa: E402
from exp_fullband import load_wav_sr  # noqa: E402

ESC = ROOT.parent / "audio-cnn" / "data" / "ESC-50-master"
SR = 8000


def stats(wav):
    x = wav / (np.abs(wav).max() + 1e-9)
    rms = np.sqrt((x ** 2).mean()) + 1e-9
    crest = float(np.abs(x).max() / rms)
    # 谱平坦度
    spec = np.abs(np.fft.rfft(x * np.hanning(len(x)))) ** 2 + 1e-12
    flat = float(np.exp(np.mean(np.log(spec))) / np.mean(spec))
    # 包络（10 ms 帧）
    hop = int(0.01 * SR)
    n = len(x) // hop
    env = np.array([np.abs(x[i * hop:(i + 1) * hop]).mean() for i in range(n)]) + 1e-9
    env = env / env.mean()
    kurt = float(((env - env.mean()) ** 4).mean() / (env.std() ** 4 + 1e-9))
    # 自相关峰（20–500 ms 滞后）
    e = env - env.mean()
    ac = np.correlate(e, e, "full")[len(e) - 1:]
    ac = ac / (ac[0] + 1e-9)
    lo, hi = int(0.02 * 100), min(int(0.5 * 100), len(ac) - 1)
    ac_peak = float(ac[lo:hi].max()) if hi > lo else 0.0
    # 慢包络调制深度
    k = max(1, int(0.5 / 0.01))
    slow = np.convolve(env, np.ones(k) / k, mode="same")
    mod_depth = float(slow.std() / (slow.mean() + 1e-9))
    # 基频强度（80–400 Hz 对应的自相关滞后）
    lag_lo, lag_hi = int(SR / 400 / hop), int(SR / 80 / hop)
    lag_lo = max(1, lag_lo); lag_hi = min(len(ac) - 1, lag_hi)
    f0str = float(ac[lag_lo:lag_hi].max()) if lag_hi > lag_lo else 0.0
    return np.array([crest, flat, kurt, ac_peak, mod_depth, f0str], dtype=np.float32)


NAMES = ["crest", "flatness", "kurt", "ac_peak", "mod_depth", "f0_strength"]


def main() -> None:
    classes, y, fold_of = load_esc()
    nC = len(classes)
    import csv
    rows = list(csv.DictReader(open(ESC / "meta" / "esc50.csv", encoding="utf-8")))
    by = defaultdict(list)
    for r in rows:
        by[r["category"]].append(ESC / "audio" / r["filename"])
    paths = [p for c in classes for p in by[c]]
    W = [load_wav_sr(p, SR) for p in paths]

    F = np.array([stats(w) for w in W], dtype=np.float32)
    print("统计量（全库中位数）：")
    print({n: round(float(np.median(F[:, i])), 3) for i, n in enumerate(NAMES)})

    # 每类均值 + 类内标准差
    per_cls = {}
    for c in range(nC):
        m = y == c
        per_cls[classes[c]] = {"mean": F[m].mean(0), "std": F[m].std(0)}
    within = float(np.mean([per_cls[c]["std"].mean() for c in per_cls]))
    between = float(np.std([per_cls[c]["mean"] for c in per_cls], axis=0).mean())
    print(f"\n类内平均标准差 {within:.3f}   类间平均标准差 {between:.3f}   "
          f"比值 {between/(within+1e-9):.2f}（>1 说明类型特征能区分类）")

    # 规则映射到 5 类（按标准化后的统计量）
    z = (F - F.mean(0)) / (F.std(0) + 1e-6)
    def rule(v):
        crest, flat, kurt, ac, mod, f0 = v
        if kurt > 1.0 or crest > 1.2:
            return "transient"
        if f0 > 0.5:
            return "speech"
        if flat > 0.15:
            return "stationary"
        if mod > 0.35:
            return "slow_env"
        if ac > 0.35:
            return "periodic"
        return "other"
    types = np.array([rule(v) for v in z])
    dist = defaultdict(int)
    for c in range(nC):
        m = y == c
        t = defaultdict(int)
        for tt in types[m]:
            t[tt] += 1
        dist[max(t, key=t.get)] += 1
    print("\n按规则分到 5 类的类别数：", dict(dist))

    # 类内类型一致性（同一类里有多少比例落在主类型）
    agree = []
    for c in range(nC):
        m = y == c
        vals, cnts = np.unique(types[m], return_counts=True)
        agree.append(cnts.max() / m.sum())
    print(f"类内类型一致率（中位）{np.median(agree):.2f}  均值 {np.mean(agree):.2f}")

    # 每类的主类型
    cls_type = {}
    for c in range(nC):
        m = y == c
        vals, cnts = np.unique(types[m], return_counts=True)
        cls_type[classes[c]] = vals[cnts.argmax()]

    out = {"names": NAMES,
           "within_std": round(within, 3), "between_std": round(between, 3),
           "consistency_median": round(float(np.median(agree)), 3),
           "consistency_mean": round(float(np.mean(agree)), 3),
           "type_of_class": cls_type,
           "per_class_mean": {c: {n: round(float(per_cls[c]["mean"][i]), 3)
                                  for i, n in enumerate(NAMES)} for c in per_cls}}
    (ROOT / "runs" / "sound_type_taxonomy.json").write_text(
        json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")

    print("\n各类主类型（示例 20 个）：")
    for c in list(cls_type)[:20]:
        print(f"  {c:24s}{cls_type[c]:12s} {np.round(per_cls[c]['mean'], 2)}")
    print("\n→ runs/sound_type_taxonomy.json")


if __name__ == "__main__":
    main()
