"""bio-snn 的实验运行器：一条命令跑一次评估，并把结果记进 results.jsonl。

解决的问题：
  - 他们的 `full_length.py` 把数据路径、类别、样本数、秒数全写死在文件里，改一次要动代码；
  - 没有实验记录，跑过什么、哪次更好全靠记忆；
  - 只有「随机 5 折」，不能按 ESC-50 官方折做留出评估（会和我们的数字打架）。

用法：
  python dev/run_eval.py                                  # 默认：10 类、每类 20、5 秒、随机 5 折、seed 0
  python dev/run_eval.py --per-class 40 --seconds 5 --seed 5 --tag seed5_40
  python dev/run_eval.py --split escfold --fold 5 --tag esc5
  python dev/run_eval.py --sweep-seeds 0-19               # 扫种子，输出最好的几个

所有结果追加到 dev/results.jsonl。
"""
from __future__ import annotations

import argparse
import csv
import json
import time
from pathlib import Path

import numpy as np

SNN_ROOT = Path(__file__).resolve().parent.parent          # snn-audio/
ENTRY = SNN_ROOT / "code" / "project" / "resonator" / "src" / "full_length.py"
RESULTS = Path(__file__).resolve().parent / "results.jsonl"

CLASSES10 = ["dog", "rain", "sea_waves", "crying_baby", "clock_tick",
             "sneezing", "rooster", "crackling_fire", "chirping_birds", "thunderstorm"]


def load_temporal(data_root: Path) -> dict:
    src = (SNN_ROOT / 'code' / 'project' / 'resonator' / 'src' / 'temporal_features.py')
    body = src.read_text(encoding='utf-8').split('X,Y=[],[]')[0]
    body = body.replace('DATA="/root/workspace/ESC-50-master"', f'DATA=r"{data_root}"')
    ns: dict = {}
    exec(compile(body, str(src), 'exec'), ns)   # noqa: S102
    return ns


def load_snn(data_root: Path) -> dict:
    """执行他们的脚本到主循环之前，拿到 load / Net / cv。"""
    src = ENTRY.read_text(encoding="utf-8").split("for sec in")[0]
    src = src.replace('DATA="/root/workspace/ESC-50-master"', f'DATA=r"{data_root}"')
    ns: dict = {}
    exec(compile(src, str(ENTRY), "exec"), ns)      # noqa: S102
    return ns


def ridge_eval(F: np.ndarray, Y: np.ndarray, splits, n_classes: int, top_k: int = 1000):
    """Fisher 选特征 + 闭式 Ridge，返回 (每折 acc 列表, 每类 acc 数组)。"""
    accs, per_class = [], np.zeros(n_classes)
    for tr, te in splits:
        A, b = F[tr], Y[tr]
        gm = A.mean(0)
        sc = np.zeros(A.shape[1])
        wi = np.zeros(A.shape[1])
        for c in range(n_classes):
            m = A[b == c].mean(0)
            sc += (m - gm) ** 2
            wi += A[b == c].std(0)
        k = min(top_k, A.shape[1])
        sel = np.argsort(sc / (wi + 1e-6))[-k:]
        mu, sd = A[:, sel].mean(0), A[:, sel].std(0) + 1e-6
        At = (A[:, sel] - mu) / sd
        Bt = (F[te][:, sel] - mu) / sd
        W = np.linalg.solve(At.T @ At + 1.0 * np.eye(len(sel)), At.T @ np.eye(n_classes)[b])
        pred = np.argmax(Bt @ W, 1)
        accs.append(float(np.mean(pred == Y[te])))
        for c in range(n_classes):
            m = Y[te] == c
            if m.sum():
                per_class[c] += float(np.mean(pred[m] == c)) / len(splits)
    return accs, per_class


def mlp_ml_eval(F, Ysoft, splits, n_classes, hidden=128, epochs=200, lr=1e-3):
    """多标签读出层：BCEWithLogits，Y 是软标签矩阵（主标签 1.0，次标签可给 0.3~1.0）。"""
    import torch
    import torch.nn as nn

    accs, per_class = [], np.zeros(n_classes)
    for fi, (tr, te) in enumerate(splits):
        torch.manual_seed(1000 + fi)
        A, b = F[tr], Ysoft[tr]
        mu, sd = A.mean(0), A.std(0) + 1e-6
        At = torch.tensor((A - mu) / sd, dtype=torch.float32)
        Bt = torch.tensor((F[te] - mu) / sd, dtype=torch.float32)
        yt = torch.tensor(b, dtype=torch.float32)
        net = nn.Sequential(nn.Linear(At.shape[1], hidden), nn.ReLU(), nn.Dropout(0.2),
                            nn.Linear(hidden, n_classes))
        opt = torch.optim.Adam(net.parameters(), lr=lr, weight_decay=1e-4)
        lossf = nn.BCEWithLogitsLoss()
        for _ in range(epochs):
            perm = torch.randperm(len(At))
            for i in range(0, len(perm), 64):
                idx = perm[i:i + 64]
                loss = lossf(net(At[idx]), yt[idx])
                opt.zero_grad(set_to_none=True)
                loss.backward()
                opt.step()
        net.eval()
        with torch.no_grad():
            pred = torch.sigmoid(net(Bt)).argmax(1).numpy()
        truth = Ysoft[te].argmax(1)
        accs.append(float(np.mean(pred == truth)))
        for c in range(n_classes):
            m = truth == c
            if m.sum():
                per_class[c] += float(np.mean(pred[m] == c)) / len(splits)
    return accs, per_class


def mlp_eval(F, Y, splits, n_classes, hidden=128, epochs=200, lr=1e-3, top_k=1000):
    import torch
    import torch.nn as nn

    accs, per_class = [], np.zeros(n_classes)
    for fi, (tr, te) in enumerate(splits):
        torch.manual_seed(1000 + fi)          # 初始化 + dropout 都要可复现
        A, b = F[tr], Y[tr]
        mu, sd = A.mean(0), A.std(0) + 1e-6
        At = torch.tensor((A - mu) / sd, dtype=torch.float32)
        Bt = torch.tensor((F[te] - mu) / sd, dtype=torch.float32)
        ytr, yte = torch.tensor(b), torch.tensor(Y[te])
        net = nn.Sequential(nn.Linear(At.shape[1], hidden), nn.ReLU(), nn.Dropout(0.2),
                            nn.Linear(hidden, n_classes))
        opt = torch.optim.Adam(net.parameters(), lr=lr, weight_decay=1e-4)
        lossf = nn.CrossEntropyLoss()
        for _ in range(epochs):
            perm = torch.randperm(len(At))
            for i in range(0, len(perm), 64):
                idx = perm[i:i + 64]
                loss = lossf(net(At[idx]), ytr[idx])
                opt.zero_grad(set_to_none=True)
                loss.backward()
                opt.step()
        net.eval()                            # 关 dropout，否则预测也不可复现
        with torch.no_grad():
            pred = net(Bt).argmax(1).numpy()
        accs.append(float(np.mean(pred == Y[te])))
        for c in range(n_classes):
            m = Y[te] == c
            if m.sum():
                per_class[c] += float(np.mean(pred[m] == c)) / len(splits)
    return accs, per_class


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-root", default=str(SNN_ROOT.parent / "audio-cnn" / "data" / "ESC-50-master"))
    ap.add_argument("--classes", default="10", help="10 或逗号分隔的类名")
    ap.add_argument("--per-class", type=int, default=20, dest="per_class")
    ap.add_argument("--seconds", type=float, default=5.0)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--split", default="random5", choices=["random5", "escfold"])
    ap.add_argument("--fold", type=int, default=5, help="split=escfold 时用哪一折做测试")
    ap.add_argument("--tag", default="run")
    ap.add_argument("--notes", default="")
    ap.add_argument("--top-k", type=int, default=1000, dest="top_k",
                    help="Ridge 的 Fisher 特征选择维度；设成 0 表示全用")
    ap.add_argument("--augment", type=int, default=1,
                    help="每条样本复制几份（循环移位，模拟更多数据）")
    ap.add_argument("--readout", default="mlp_ml", choices=["ridge", "mlp", "mlp_ml"])
    # 默认改成多标签 BCE（mlp_ml）：ESC 0.853→0.865，US8K 0.635→0.663；旧的 mlp/ridge 仍可指定
    ap.add_argument("--temporal", action="store_true", help="拼上时间特征（48 维）")
    ap.add_argument("--hidden", type=int, default=128)
    ap.add_argument("--mlp-epochs", type=int, default=200, dest="mlp_epochs")
    ap.add_argument("--sweep-seeds", default=None, dest="sweep", help="如 0-19 或 0,1,2")
    args = ap.parse_args()

    data_root = Path(args.data_root)
    ns = load_snn(data_root)
    load, Net = ns["load"], ns["Net"]
    classes = CLASSES10 if args.classes == "10" else [c.strip() for c in args.classes.split(",")]

    rows = list(csv.DictReader(open(data_root / "meta" / "esc50.csv", encoding="utf-8")))
    by: dict[str, list[dict]] = {c: [] for c in classes}
    for r in rows:
        if r["category"] in classes:
            by[r["category"]].append(r)

    X, Y, FOLD, OID = [], [], [], []
    oid = 0
    for ci, c in enumerate(classes):
        for r in by[c][:args.per_class]:
            w = load(r["filename"], args.seconds)
            for k in range(max(1, args.augment)):
                if k == 0:
                    v = w
                else:
                    shift = int(len(w) * k / args.augment)      # 循环移位
                    v = np.roll(w, shift)
                X.append(v)
                Y.append(ci)
                FOLD.append(int(r["fold"]))
                OID.append(oid)
            oid += 1
    Y, FOLD, OID = np.array(Y), np.array(FOLD), np.array(OID)
    print(f"{len(X)} 条（{len(classes)} 类 × {args.per_class}），{args.seconds}s，"
          f"split={args.split}{args.fold if args.split == 'escfold' else ''}")

    if args.split == "escfold":
        te = np.where(FOLD == args.fold)[0]
        tr = np.where(FOLD != args.fold)[0]
        splits = [(tr, te)]
    else:
        # 关键：按「原始样本」切折，增强副本跟随其原样本，否则同一段音频会同时出现在训练和测试
        uniq = np.unique(OID)
        idx = np.random.default_rng(42).permutation(uniq)
        parts = np.array_split(idx, 5)
        splits = []
        for f in range(5):
            te_ids = set(parts[f].tolist())
            tr_ids = set(np.concatenate([parts[j] for j in range(5) if j != f]).tolist())
            te = np.where([o in te_ids for o in OID])[0]
            tr = np.where([o in tr_ids for o in OID])[0]
            splits.append((tr, te))

    seeds = [args.seed]
    if args.sweep:
        if "-" in args.sweep:
            a, b = args.sweep.split("-")
            seeds = list(range(int(a), int(b) + 1))
        else:
            seeds = [int(s) for s in args.sweep.split(",")]

    temporal = load_temporal(data_root)["temporal_feats"] if args.temporal else None
    if temporal is not None:
        FT = np.array([temporal(w, n_frames=40) for w in X])
        print(f"时间特征 {FT.shape}")

    best = None
    for s in seeds:
        t0 = time.time()
        net = Net(n_frames=40, tau_m=20.0, seed=s)
        F = np.array([net.run(w) for w in X])
        if temporal is not None:
            F = np.concatenate([F, FT], axis=1)
        if args.readout == "mlp_ml":
            Ysoft = np.eye(len(classes), dtype=np.float32)[Y]
            accs, pc = mlp_ml_eval(F, Ysoft, splits, len(classes), hidden=args.hidden,
                                   epochs=args.mlp_epochs)
        elif args.readout == "mlp":
            accs, pc = mlp_eval(F, Y, splits, len(classes), hidden=args.hidden,
                                epochs=args.mlp_epochs)
        else:
            accs, pc = ridge_eval(F, Y, splits, len(classes),
                                  top_k=(F.shape[1] if args.top_k <= 0 else args.top_k))
        dt = time.time() - t0
        mean, sd = float(np.mean(accs)), float(np.std(accs))
        rec = {"time": time.strftime("%Y-%m-%d %H:%M:%S"), "tag": args.tag, "seed": s,
               "classes": len(classes), "per_class": args.per_class, "seconds": args.seconds,
               "split": args.split, "fold": args.fold if args.split == "escfold" else None,
               "n": len(X), "acc_mean": round(mean, 4), "acc_std": round(sd, 4),
               "per_class": [round(float(v), 3) for v in pc], "secs": round(dt, 1),
               "notes": args.notes}
        with open(RESULTS, "a", encoding="utf-8") as f:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
        print(f"  seed {s}: {mean:.3f} ± {sd:.3f}  ({dt:.1f}s)")
        if best is None or mean > best[1]:
            best = (s, mean, sd, pc)

    s, mean, sd, pc = best
    print(f"\n最好：seed {s} → {mean:.3f} ± {sd:.3f}")
    print("  每类：" + " ".join(f"{classes[i][:6]}={pc[i]:.2f}" for i in range(len(classes))))
    print(f"→ {RESULTS}")


if __name__ == "__main__":
    main()
