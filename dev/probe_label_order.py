"""FSD50K 的多标签顺序，是不是按「影响力/显著性」排的？

两个可测的假设：

  H1 顺序 = 特异性：第一个标签通常是**具体事件**，而不是 Animal / Human_voice 这类上位类。
  H2 顺序 = 声学显著性：第一个标签是这段音频里**最响/最像**的那个声音。

H1 用全量统计检验（7241 条）；H2 用 rain+thunder 的 164 条配对片段，
训练一个二分类器（ESC 的 rain vs thunder），看它给这些片段的分数跟标签顺序是否一致。

用法：python dev/probe_label_order.py
"""
from __future__ import annotations

import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "dev"))
from run_eval import load_snn, load_temporal, mlp_eval  # noqa: E402

from scipy.io import wavfile                       # noqa: E402
from scipy.signal import resample_poly             # noqa: E402

ESC = ROOT.parent / "audio-cnn" / "data" / "ESC-50-master"
POOL = ROOT / "data" / "pool"
SR = 8000

# AudioSet 里的一级/上位类（常作为共现标签出现）
PARENT = {
    "Animal", "Domestic_sounds_and_home_sounds", "Human_voice", "Music",
    "Musical_instrument", "Vehicle", "Mechanisms", "Tools", "Liquid", "Water",
    "Glass", "Wood", "Hands", "Wind", "Fire", "Explosion", "Alarm", "Bell",
    "Percussion", "String", "Keyboard_(musical)", "Brass", "Woodwind",
    "Speech", "Singing", "Male_voice", "Female_voice", "Child_speech_and_kid_speaking",
    "Motor_vehicle_(road)", "Domestic_animals_and_pets", "Wild_animals",
    "Bird", "Crow", "Crowd", "Crying_and_sobbing", "Laughter", "Breathing",
    "Respiratory_sounds", "Human_group_actions", "Sound_effects", "Synthesizer",
    "Ambient_noise", "Background_noise", "Noise",
}


def load_wav(path: Path) -> np.ndarray:
    fs, x = wavfile.read(path)
    x = x.astype(np.float32)
    if x.ndim > 1:
        x = x.mean(1)
    if fs != SR:
        g = np.gcd(SR, fs)
        x = resample_poly(x, SR // g, fs // g)
    return x / (np.abs(x).max() + 1e-9)


def main() -> None:
    man = [json.loads(l) for l in
           (POOL / "manifest.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    fsd, seen = [], set()
    for r in man:
        if r["source"] != "fsd50k" or r["path"] in seen:
            continue
        seen.add(r["path"])
        fsd.append(r)
    print(f"FSD50K 片段（去重后）{len(fsd)} 条")

    # ---- H1：第一个标签是不是上位类 ----
    first_is_parent = sum(1 for r in fsd if r["orig_labels"][0] in PARENT)
    all_labels = [l for r in fsd for l in r["orig_labels"]]
    base = sum(1 for l in all_labels if l in PARENT) / len(all_labels)
    print(f"\nH1 顺序=特异性")
    print(f"  第一个标签是上位类的比例：{first_is_parent/len(fsd):.3f}")
    print(f"  全部标签里上位类占比（基准）：{base:.3f}")
    print(f"  → 若远低于基准，说明第一个标签偏好具体事件")

    # 第一个/最后一个标签的具体例子
    print("  例子（前 5 条多标签）：")
    multi = [r for r in fsd if r["n_labels"] >= 2][:5]
    for r in multi:
        print(f"    {r['orig_labels']}")

    # ---- H2：顺序=声学显著性（rain+thunder 配对）----
    per_file = {}
    for r in fsd:
        per_file.setdefault(Path(r["path"]).name, r)
    pairs = [r for r in per_file.values()
             if {"Rain", "Thunder"} <= set(r["orig_labels"])]
    print(f"\nH2 顺序=显著性：rain+thunder 配对片段 {len(pairs)} 条")
    order = Counter()
    for r in pairs:
        labs = r["orig_labels"]
        i_r, i_t = labs.index("Rain"), labs.index("Thunder")
        order["Thunder 在前" if i_t < i_r else "Rain 在前"] += 1
    print(f"  标签顺序分布：{dict(order)}")

    # 训练 rain vs thunder 二分类（ESC 数据），给配对片段打分
    import csv
    rows = list(csv.DictReader(open(ESC / "meta" / "esc50.csv", encoding="utf-8")))
    rain = [ESC / "audio" / r["filename"] for r in rows if r["category"] == "rain"]
    th = [ESC / "audio" / r["filename"] for r in rows if r["category"] == "thunderstorm"]
    ns = load_snn(ESC)
    net = ns["Net"](seed=1)
    temporal = load_temporal(ESC)["temporal_feats"]

    def feat(p: Path) -> np.ndarray:
        w = load_wav(p)
        return np.concatenate([net.run(w), temporal(w)])

    Xtr = np.array([feat(p) for p in rain + th])
    ytr = np.array([0] * len(rain) + [1] * len(th))
    Xp = np.array([feat(POOL / "fsd50k" / "rain" / Path(r["path"]).name) for r in pairs])
    # 用全量训练（这里只关心打分，不做交叉验证）
    from run_eval import mlp_eval
    # 直接拿训练好的模型打分：借用 mlp_eval 训一次，再用同一模型预测
    import torch
    import torch.nn as nn

    mu, sd = Xtr.mean(0), Xtr.std(0) + 1e-6
    A = torch.tensor((Xtr - mu) / sd, dtype=torch.float32)
    B = torch.tensor((Xp - mu) / sd, dtype=torch.float32)
    torch.manual_seed(1000)
    net2 = nn.Sequential(nn.Linear(A.shape[1], 128), nn.ReLU(), nn.Dropout(0.2), nn.Linear(128, 2))
    opt = torch.optim.Adam(net2.parameters(), lr=1e-3, weight_decay=1e-4)
    lossf = nn.CrossEntropyLoss()
    y = torch.tensor(ytr)
    for _ in range(200):
        perm = torch.randperm(len(A))
        for i in range(0, len(perm), 64):
            idx = perm[i:i + 64]
            loss = lossf(net2(A[idx]), y[idx])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
    net2.eval()
    with torch.no_grad():
        prob_thunder = torch.softmax(net2(B), 1)[:, 1].numpy()

    preds_thunder = (prob_thunder > 0.5)
    print(f"  配对片段被判为 thunder 的比例：{preds_thunder.mean():.3f}"
          f"（均值 P(thunder)={prob_thunder.mean():.3f}）")
    if order["Thunder 在前"] and order["Rain 在前"]:
        agree = ((preds_thunder) & (np.array([
            (r["orig_labels"].index("Thunder") < r["orig_labels"].index("Rain"))
            for r in pairs]))).sum()
        n_th_first = order["Thunder 在前"]
        print(f"  「Thunder 在前」的 {n_th_first} 条里，模型也判 thunder 的：{agree}/{n_th_first}")

    (ROOT / "runs" / "label_order.json").write_text(json.dumps(
        {"n_clips": len(fsd), "first_is_parent": first_is_parent / len(fsd),
         "parent_share": base, "pair_order": dict(order),
         "pair_pred_thunder": float(preds_thunder.mean()),
         "pair_mean_p_thunder": float(prob_thunder.mean())}, ensure_ascii=False, indent=2),
        encoding="utf-8")
    print("\n→ runs/label_order.json")


if __name__ == "__main__":
    main()
