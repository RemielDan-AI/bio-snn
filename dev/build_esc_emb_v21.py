"""用 v21 主干重算 ESC 的 512 维嵌入（与 new_audio_predict.ModelV21 同一套）。

背景：runs/continual_emb.npz 里的嵌入是「只在任务 1+2 训练过的主干」算的，
      和新音频用的 v21 主干不是同一个空间 → 混用会让头部塌缩
      （症状：加了新样本后 rain→wind 0.70、rooster→door_creaks 0.87）。

产出：runs/esc_emb_v21.npz（Z: 2000×512，顺序与 official_eval.load_esc 一致）

用法：python dev/build_esc_emb_v21.py
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "dev"))
from official_eval import load_esc  # noqa: E402
from exp_mel_cnn import mel_filterbank, mel_spec  # noqa: E402
from exp_sound_type_features import type_stats  # noqa: E402
from exp_verify_second_half import build_features  # noqa: E402
from exp_fullband import load_wav_sr  # noqa: E402

ESC = ROOT.parent / "audio-cnn" / "data" / "ESC-50-master"
FRAMES = 300


def main() -> None:
    classes, y, fold_of = load_esc()
    d = torch.load(ROOT / "models" / "mel-hybrid-v21.pt", map_location="cpu", weights_only=False)
    from exp_mel_cnn import HybridMel
    m = HybridMel(384, len(classes))
    m.load_state_dict(d["state_dict"])
    m.eval()
    norm = d["norm"]

    MEL = np.load(ROOT / "runs" / "mel64_8k.npy")[:, None, :, 0:250]
    PF = np.load(ROOT / "runs" / "feat_perframe.npy")
    ENV = np.load(ROOT / "runs" / "feat_frame_env12.npy")
    base = build_features(PF, ENV, 0, 40)

    import csv
    rows = list(csv.DictReader(open(ESC / "meta" / "esc50.csv", encoding="utf-8")))
    by = {}
    for r in rows:
        by.setdefault(r["category"], []).append(ESC / "audio" / r["filename"])
    paths = [p for c in classes for p in by[c]]
    t0 = time.time()
    TS = np.array([type_stats(load_wav_sr(p, 8000)) for p in paths], dtype=np.float32)
    print(f"类型统计量 {time.time()-t0:.0f}s")
    X = np.hstack([base, TS]).astype(np.float32)

    sm = np.array(norm["sm"], dtype=np.float32)
    ss = np.array(norm["ss"], dtype=np.float32)
    Xn = (X - sm) / (ss + 1e-6)
    E = torch.tensor((MEL - norm["mu"]) / (norm["sd"] + 1e-6), dtype=torch.float32)

    feats = []
    with torch.no_grad():
        for i in range(0, len(E), 128):
            z = m.cnn.f(E[i:i + 128])
            c = torch.cat([m.cnn.avg(z).flatten(1), m.cnn.mx(z).flatten(1)], 1)
            h = m.mlp(torch.tensor(Xn[i:i + 128], dtype=torch.float32))
            feats.append(torch.cat([c, h], 1).numpy())
    Z = np.vstack(feats).astype(np.float32)
    np.savez_compressed(ROOT / "runs" / "esc_emb_v21.npz", Z=Z, y=y, classes=np.array(classes, dtype=object))
    print(f"ESC 嵌入 {Z.shape} 保存完成（总 {time.time()-t0:.0f}s）")


if __name__ == "__main__":
    main()
