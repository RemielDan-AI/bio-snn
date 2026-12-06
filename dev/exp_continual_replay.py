"""持续性学习（方案 B）：冻结主干 + 特征回放 + 可扩展头部。

实验设计（类增量 5×10）：
  50 类按类名排序切成 5 个任务，每任务 10 类
  主干（mel CNN + SNN MLP）只在**任务 1+2**（20 类，800 条）上训练，之后冻结
  任务 3/4/5 的 160 条样本「未来才到」，主干从未见过 —— 用于测新类学习

三种协议：
  (a) 联合训练（上界）：头部见全部 5 个任务
  (b) 逐步微调无回放：每步只用新任务数据训头部 → 灾难性遗忘
  (c) **回放（方案 B）**：每步用新任务 + 缓存旧嵌入一起训头部

指标：
  ACC  学完全部后 50 类的平均准确率
  BWT  每个旧任务「学完时」与「全学完后」的准确率差（负值=遗忘）

用法：python dev/exp_continual_replay.py [--reuse]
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
from exp_mel_cnn import HybridMel, mel_spec, mel_filterbank  # noqa: E402
from exp_verify_second_half import build_features  # noqa: E402
from exp_sound_type_features import type_stats  # noqa: E402
from exp_fullband import load_wav_sr  # noqa: E402

ESC = ROOT.parent / "audio-cnn" / "data" / "ESC-50-master"
N_TASKS, PER_TASK = 5, 10


def main() -> None:
    classes, y, fold_of = load_esc()
    nC = len(classes)
    MEL = np.load(ROOT / "runs" / "mel64_8k.npy")[:, None, :, 0:250]
    PF = np.load(ROOT / "runs" / "feat_perframe.npy")
    ENV = np.load(ROOT / "runs" / "feat_frame_env12.npy")
    Xs = build_features(PF, ENV, 0, 40)

    cache = ROOT / "runs" / "continual_emb.npz"
    if cache.exists() and "--reuse" in sys.argv:
        d = np.load(cache)
        F = d["F"]
        print(f"复用嵌入 {F.shape}")
    else:
        import csv
        rows = list(csv.DictReader(open(ESC / "meta" / "esc50.csv", encoding="utf-8")))
        by = {}
        for r in rows:
            by.setdefault(r["category"], []).append(ESC / "audio" / r["filename"])
        paths = [p for c in classes for p in by[c]]
        TS = np.array([type_stats(load_wav_sr(p, 8000)) for p in paths], dtype=np.float32)
        X = np.hstack([Xs, TS]).astype(np.float32)

        # 任务划分
        tasks = [list(range(t * PER_TASK, (t + 1) * PER_TASK)) for t in range(N_TASKS)]
        old_cls = set(tasks[0] + tasks[1])
        tr_mask = np.isin(y, list(old_cls))
        idx = np.where(tr_mask)[0]
        print(f"主干训练集：任务1+2，{len(idx)} 条，{len(old_cls)} 类")

        E = torch.tensor(MEL[idx])
        mu, sd = E.mean(), E.std() + 1e-6
        A = (E - mu) / sd
        sm, ss = X[idx].mean(0), X[idx].std(0) + 1e-6
        Xa = torch.tensor((X[idx] - sm) / ss, dtype=torch.float32)
        # 主干用全部 50 类的输出头（但只见过 20 类）
        torch.manual_seed(5)
        m = HybridMel(X.shape[1], nC)
        opt = torch.optim.Adam(m.parameters(), lr=1e-3, weight_decay=1e-4)
        sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=20)
        lf = nn.CrossEntropyLoss(label_smoothing=0.05)
        yt = torch.tensor(y[idx])
        t0 = time.time()
        for ep in range(20):
            perm = torch.randperm(len(A))
            for i in range(0, len(perm), 64):
                ii = perm[i:i + 64]
                loss = lf(m(A[ii], Xa[ii]), yt[ii])
                opt.zero_grad(set_to_none=True)
                loss.backward()
                opt.step()
            sch.step()
        m.eval()
        print(f"主干训练完成 {time.time()-t0:.0f}s")

        Ea = torch.tensor(MEL)
        Aall = (Ea - mu) / sd
        Xall = torch.tensor((X - sm) / ss, dtype=torch.float32)
        feats = []
        with torch.no_grad():
            for i in range(0, len(Aall), 64):
                z = m.cnn.f(Aall[i:i + 64])
                c = torch.cat([m.cnn.avg(z).flatten(1), m.cnn.mx(z).flatten(1)], 1)
                h = m.mlp(Xall[i:i + 64])
                feats.append(torch.cat([c, h], 1).numpy())
        F = np.vstack(feats).astype(np.float32)
        np.savez_compressed(cache, F=F)
        print(f"嵌入 {F.shape}")

    # ---------- 头部与协议 ----------
    tasks = [list(range(t * PER_TASK, (t + 1) * PER_TASK)) for t in range(N_TASKS)]
    muF, sdF = F.mean(0), F.std(0) + 1e-6
    Z = (F - muF) / sdF

    def head_fit(Ztr, ytr, n_cls, epochs=80, seed=0):
        torch.manual_seed(seed)
        m = nn.Sequential(nn.Linear(Ztr.shape[1], 256), nn.ReLU(), nn.Dropout(0.2),
                          nn.Linear(256, n_cls))
        opt = torch.optim.Adam(m.parameters(), lr=1e-3, weight_decay=1e-4)
        sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
        lf = nn.CrossEntropyLoss()
        Xt = torch.tensor(Ztr, dtype=torch.float32)
        yt = torch.tensor(ytr)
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

    # 每类 40 条：前 30 训练、后 10 测试（按类内顺序确定性切分）
    order = np.arange(len(y))
    tr_idx, te_idx = [], []
    for c in range(nC):
        idx = np.where(y == c)[0]
        tr_idx.extend(idx[:30].tolist())
        te_idx.extend(idx[30:].tolist())
    tr_idx, te_idx = np.array(tr_idx), np.array(te_idx)
    tr_of = {c: np.array([i for i in tr_idx if y[i] == c]) for c in range(nC)}
    te_of = {c: np.array([i for i in te_idx if y[i] == c]) for c in range(nC)}

    def acc_test(m, cls_list):
        idx = np.concatenate([te_of[c] for c in cls_list])
        with torch.no_grad():
            pr = m(torch.tensor(Z[idx], dtype=torch.float32)).argmax(1).numpy()
        return float(np.mean(pr == y[idx]))

    results = {}
    # (c) 回放
    seen, Zbuf, ybuf = [], [], []
    acc_after_learn = {}
    t0 = time.time()
    for t, cls in enumerate(tasks):
        idx = np.concatenate([tr_of[c] for c in cls])
        seen += cls
        Zbuf.append(Z[idx]); ybuf.append(y[idx])
        m = head_fit(np.vstack(Zbuf), np.concatenate(ybuf), nC, seed=100 + t)
        acc_now = acc_test(m, seen)
        acc_after_learn[t] = acc_now
        print(f"  [回放] 任务{t+1}: 已见 {len(seen)} 类，当前 ACC {acc_now:.3f}", flush=True)
    acc_final = acc_test(m, list(range(nC)))
    bwt = np.mean([acc_after_learn[t] - acc_test(m, tasks[t]) for t in range(N_TASKS - 1)])
    results["replay"] = {"acc": round(acc_final, 4),
                         "bwt": round(float(-bwt), 4),
                         "sec": round(time.time() - t0, 1)}

    # (b) 无回放
    seen, acc_after_learn = [], {}
    t0 = time.time()
    for t, cls in enumerate(tasks):
        idx = np.concatenate([tr_of[c] for c in cls])
        seen += cls
        m2 = head_fit(Z[idx], y[idx], nC, seed=200 + t)
        acc_after_learn[t] = acc_test(m2, seen)
    acc_final2 = acc_test(m2, list(range(nC)))
    bwt2 = np.mean([acc_after_learn[t] - acc_test(m2, tasks[t]) for t in range(N_TASKS - 1)])
    results["no_replay"] = {"acc": round(acc_final2, 4),
                            "bwt": round(float(-bwt2), 4),
                            "sec": round(time.time() - t0, 1)}

    # (a) 联合训练（上界）
    t0 = time.time()
    m3 = head_fit(Z[tr_idx], y[tr_idx], nC, seed=300)
    results["joint"] = {"acc": round(acc_test(m3, list(range(nC))), 4),
                        "bwt": 0.0, "sec": round(time.time() - t0, 1)}

    for k, v in results.items():
        print(f"{k:10s} ACC {v['acc']:.3f}  BWT(-遗忘) {v['bwt']:+.3f}  ({v['sec']:.0f}s)")
    (ROOT / "runs" / "continual_replay.json").write_text(
        json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
    print("\n→ runs/continual_replay.json")


if __name__ == "__main__":
    main()
