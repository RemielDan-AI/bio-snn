"""对比：混合任务里召回最低的那些类，在**单源**任务里到底准不准？

目的：区分两种「难」
  (a) 类本身难（单源也差）→ 需要更好的特征/数据
  (b) 类被另一个源盖住（单源很好、混合很差）→ 需要分离能力

做法：
  1. 用 v19 的 B'（全 5 秒 mel + SNN）跑官方 5 折，保存每个样本的预测
  2. 算 50 类的单源准确率
  3. 与 runs/mixture_perclass.json 的混合召回并列对比

用法：python dev/exp_single_perclass.py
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
from official_eval import load_esc, official_folds  # noqa: E402
from exp_stream_mel import train_win  # noqa: E402
from exp_verify_second_half import build_features  # noqa: E402


def main() -> None:
    classes, y, fold_of = load_esc()
    folds = official_folds(fold_of)
    nC = len(classes)
    MEL = np.load(ROOT / "runs" / "mel64_8k.npy")
    PF = np.load(ROOT / "runs" / "feat_perframe.npy")
    ENV = np.load(ROOT / "runs" / "feat_frame_env12.npy")
    Xs = build_features(PF, ENV, 0, 40)

    t0 = time.time()
    acc, std, probs = train_win(MEL, Xs, y, folds, nC, 0, 250, epochs=30, seed=200)
    print(f"单源 B' 准确率 {acc:.3f} ± {std:.3f}  ({time.time()-t0:.0f}s)")

    pred = probs.argmax(1)
    per_cls = {}
    for c in range(nC):
        m = y == c
        per_cls[classes[c]] = (float((pred[m] == c).mean()), int(m.sum()))

    mix = json.loads((ROOT / "runs" / "mixture_perclass.json").read_text(encoding="utf-8"))
    hard = [d["class"] for d in mix["worst15"]]
    good = [d["class"] for d in mix["best10"]]
    mix_rec = {d["class"]: d["recall"] for d in mix["worst15"] + mix["best10"]}

    print(f"\n{'类别':24s}{'单源准确率':>10s}{'混合召回':>10s}{'差':>8s}")
    rows = []
    for c in hard + good:
        a = per_cls[c][0]
        r = mix_rec.get(c, float("nan"))
        rows.append({"class": c, "single_acc": round(a, 3), "mixture_recall": r,
                     "diff": round(a - r, 3)})
        print(f"{c:24s}{a:10.3f}{r:10.3f}{a-r:8.3f}")

    hard_single = np.mean([per_cls[c][0] for c in hard])
    good_single = np.mean([per_cls[c][0] for c in good])
    print(f"\n难类（混合最差 15）的单源平均准确率 {hard_single:.3f}")
    print(f"好类（混合最好 10）的单源平均准确率 {good_single:.3f}")
    print(f"全部 50 类单源平均（宏） {np.mean([v[0] for v in per_cls.values()]):.3f}")

    out = {"single_overall": round(acc, 4), "rows": rows,
           "hard_single_mean": round(float(hard_single), 4),
           "good_single_mean": round(float(good_single), 4),
           "per_class_all": {k: round(v[0], 3) for k, v in per_cls.items()}}
    (ROOT / "runs" / "single_perclass.json").write_text(
        json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")

    # 最差的单源类
    worst_single = sorted(per_cls.items(), key=lambda kv: kv[1][0])[:12]
    print("\n单源最差 12 类：")
    for k, v in worst_single:
        print(f"  {k:24s}{v[0]:.3f}")
    print("\n→ runs/single_perclass.json")


if __name__ == "__main__":
    main()
