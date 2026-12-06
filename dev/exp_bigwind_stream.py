"""两个新文件怎么用：溪流肯定新类，大风+雨该归谁？

实测背景：
  大风+雨  谱：1.6–3.2 kHz 占 49.7%（高频主导）——**和 ESC 的 rain 完全不像**
           （ESC rain 是 200–800 Hz 主导）
  溪流    谱：400–1600 Hz 占 75%——和 ESC 的 pouring_water 有点像但不完全

三种处理方式对比（各 10 条样本）：
  A 大风+雨 → 并入 wind
  B 大风+雨 → 新建类「大风夹雨」
  C 大风+雨 → 不加入（只用溪流）

评测：
  ESC 500 条保留（重点看 rain / wind 是否被拉坏）
  溪流 40 块
  大风+雨 40 块

用法：python dev/exp_bigwind_stream.py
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
from learn_new_audio import load_wav8k, chunks  # noqa: E402
from new_audio_predict import ModelV21  # noqa: E402

N_SHOT, N_TEST = 10, 40


def main() -> None:
    classes, y, _ = load_esc()
    nC = len(classes)
    Zesc = np.load(ROOT / "runs" / "esc_emb_v21.npz")["Z"].astype(np.float32)
    mu, sd = Zesc.mean(0), Zesc.std(0) + 1e-6
    tr = np.concatenate([np.where(y == c)[0][:30] for c in range(nC)])
    te = np.concatenate([np.where(y == c)[0][30:] for c in range(nC)])

    cache = ROOT / "runs" / "bigwind_stream_emb.npz"
    if cache.exists():
        d = np.load(cache, allow_pickle=True)
        E, src = d["E"], list(d["src"])
        print(f"复用嵌入 {E.shape}")
    else:
        mv = ModelV21()
        E, src = [], []
        t0 = time.time()
        for tag, fn in (("stream", "stream_8k.wav"), ("bigwind", "bigwind_8k.wav")):
            cs = chunks(load_wav8k(ROOT / "data" / fn))
            mid = len(cs) // 3
            cs = cs[mid: mid + N_SHOT + N_TEST]
            for ch in cs:
                E.append(mv.embed(ch)[1])
                src.append(tag)
            print(f"  {tag}: {len(cs)} 块 ({time.time()-t0:.0f}s)", flush=True)
        E = np.array(E, dtype=np.float32)
        src = np.array(src, dtype=object)
        np.savez_compressed(cache, E=E, src=src)

    def run(name, bigwind_mode):
        """bigwind_mode: 'wind' | 'new' | 'skip'"""
        lab = dict(new_labels=[], tr=[], te=[])
        idx_tr, idx_te, ltr, lte = [], [], [], []
        next_id = nC
        # 溪流 → 新类
        stream_c = next_id; next_id += 1
        ii = np.where(np.array(src) == "stream")[0]
        idx_tr += ii[:N_SHOT].tolist(); idx_te += ii[N_SHOT:N_SHOT + N_TEST].tolist()
        ltr += [stream_c] * N_SHOT; lte += [stream_c] * N_TEST
        # 大风+雨
        ib = np.where(np.array(src) == "bigwind")[0]
        if bigwind_mode == "wind":
            bw_c = classes.index("wind")
        elif bigwind_mode == "new":
            bw_c = next_id; next_id += 1
        else:
            bw_c = None
        if bw_c is not None:
            idx_tr += ib[:N_SHOT].tolist(); idx_te += ib[N_SHOT:N_SHOT + N_TEST].tolist()
            ltr += [bw_c] * N_SHOT; lte += [bw_c] * N_TEST

        Ztr = np.vstack([(Zesc[tr] - mu) / sd, (E[idx_tr] - mu) / sd])
        ytr = np.concatenate([y[tr], np.array(ltr)])
        Zte = (E[idx_te] - mu) / sd
        yte = np.array(lte)

        torch.manual_seed(0)
        m = nn.Sequential(nn.Linear(512, 256), nn.ReLU(), nn.Dropout(0.2), nn.Linear(256, next_id))
        opt = torch.optim.Adam(m.parameters(), lr=1e-3, weight_decay=1e-4)
        sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=80)
        lf = nn.CrossEntropyLoss()
        Xt, yt = torch.tensor(Ztr), torch.tensor(ytr)
        for ep in range(80):
            perm = torch.randperm(len(Xt))
            for i in range(0, len(perm), 128):
                i2 = perm[i:i + 128]
                loss = lf(m(Xt[i2]), yt[i2])
                opt.zero_grad(set_to_none=True); loss.backward(); opt.step()
            sch.step()
        m.eval()
        with torch.no_grad():
            esc = m(torch.tensor((Zesc[te] - mu) / sd)).argmax(1).numpy()
            newp = m(torch.tensor(Zte)).argmax(1).numpy()
        esc_acc = float(np.mean(esc == y[te]))
        rain_acc = float(np.mean(esc[y[te] == classes.index("rain")] == classes.index("rain")))
        wind_acc = float(np.mean(esc[y[te] == classes.index("wind")] == classes.index("wind")))
        new_acc = float(np.mean(newp == yte))
        # 溪流/大风 分开看
        st_mask = yte == stream_c
        st_acc = float(np.mean(newp[st_mask] == stream_c))
        bw_acc = None
        if bw_c is not None:
            bw_mask = yte == bw_c
            bw_acc = float(np.mean(newp[bw_mask] == bw_c))
        res = {"esc": round(esc_acc, 4), "rain": round(rain_acc, 3), "wind": round(wind_acc, 3),
               "new": round(new_acc, 3), "stream": round(st_acc, 3),
               "bigwind": None if bw_acc is None else round(bw_acc, 3)}
        print(f"{name:24s} ESC {esc_acc:.3f} (rain {rain_acc:.2f} wind {wind_acc:.2f})  "
              f"溪流 {st_acc:.3f}  大风+雨 {'—' if bw_acc is None else f'{bw_acc:.3f}'}")
        return res

    out = {}
    out["A 大风→wind"] = run("A 大风+雨 并入 wind", "wind")
    out["B 大风→新类"] = run("B 大风+雨 新建类", "new")
    out["C 只用溪流"] = run("C 不加大风+雨", "skip")
    (ROOT / "runs" / "bigwind_stream.json").write_text(
        json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print("\n→ runs/bigwind_stream.json")


if __name__ == "__main__":
    main()
