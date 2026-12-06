"""持续学习头部的 Python 接口（给程序调用，不用记命令行参数）。

示例：
    import sys; sys.path.insert(0, "dev")
    from continual_api import ContinualHead

    h = ContinualHead.load()
    print(h.classes())                       # 56 个类名
    print(h.predict_wav("data/reeds_8k.wav", n_chunks=3))
    # → [{'chunk': 0, 'start_sec': 0.0, 'labels': ['wind', '水边草木'], 'scores': {...}}]

    # 学一个新类
    h.learn("data/x.wav", ["新风声"], shots=10)

    # 从植被录音里挖阵风补 wind
    h.learn_gust("data/leaves_8k.wav", env_class="树叶沙沙", shots=30)

注意：
  - 每次 learn 都会重写 models/head-multilabel.pt 和 runs/continual_buffer_ml.npz
  - 主干（mel-hybrid-v21）始终冻结；只有头部被训练
  - 多条 learn 调用是累加的（不会遗忘，靠的是全量特征回放）
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "dev"))

from learn_new_audio import (  # noqa: E402
    BUFFER, HEAD, SR, chunks, ensure_cols, fit, load_buffer, load_wav8k, low_share,
)
from new_audio_predict import ModelV21  # noqa: E402


class ContinualHead:
    """可扩展的多标签头部（56 类起，随时可加）。"""

    def __init__(self, net, labels, mu, sd, buffer):
        self.net = net
        self.labels = labels
        self.mu = mu
        self.sd = sd
        self.buffer = buffer
        self._mv = None

    # ---------- 加载 ----------
    @classmethod
    def load(cls, head_path=None):
        p = Path(head_path) if head_path else HEAD
        if not p.exists():
            raise FileNotFoundError(f"还没训练过头部：{p}，先跑 dev/build_final_head.py")
        d = torch.load(p, map_location="cpu", weights_only=False)
        Zb, Yb, labels, mu, sd = load_buffer()
        return cls(d["net"], d["labels"], d["mu"], d["sd"], (Zb, Yb))

    @property
    def mv(self):
        if self._mv is None:
            self._mv = ModelV21()
        return self._mv

    # ---------- 查询 ----------
    def classes(self):
        return list(self.labels)

    def stats(self):
        Zb, Yb = self.buffer
        return {"n_samples": int(len(Zb)), "n_classes": len(self.labels),
                "counts": {self.labels[c]: int(Yb[:, c].sum()) for c in range(len(self.labels))
                           if Yb[:, c].sum() > 0}}

    # ---------- 预测 ----------
    def _embed(self, wav8k):
        return self.mv.embed(wav8k)[1]

    def _decode(self, emb, rel):
        e = (emb - self.mu) / (self.sd + 1e-6)
        with torch.no_grad():
            p = torch.sigmoid(self.net(torch.tensor(e[None], dtype=torch.float32)))[0].numpy()
        keep = np.where(p >= rel * p.max())[0]
        keep = keep[np.argsort(-p[keep])]
        return [self.labels[j] for j in keep], {self.labels[j]: float(p[j]) for j in keep}

    def predict_wav(self, path, n_chunks=None, rel=0.9):
        """把 wav 切 5 秒块并逐块预测。"""
        x = load_wav8k(path)
        cs = chunks(x)
        if n_chunks:
            cs = cs[:n_chunks]
        out = []
        for i, c in enumerate(cs):
            labs, sc = self._decode(self._embed(c), rel)
            out.append({"chunk": i, "start_sec": i * 5.0, "labels": labs, "scores": sc})
        return out

    def predict_array(self, wav, sr=8000, n_chunks=None, rel=0.9):
        """直接给 numpy 波形（单声道，sr 默认 8000；其他采样率会自动重采样）。"""
        from scipy.signal import resample_poly
        x = np.asarray(wav, dtype=np.float32)
        if x.ndim > 1:
            x = x.mean(1)
        if sr != SR:
            g = np.gcd(SR, int(sr))
            x = resample_poly(x, SR // g, int(sr) // g).astype(np.float32)
        cs = chunks(x)
        if n_chunks:
            cs = cs[:n_chunks]
        out = []
        for i, c in enumerate(cs):
            labs, sc = self._decode(self._embed(c), rel)
            out.append({"chunk": i, "start_sec": i * 5.0, "labels": labs, "scores": sc})
        return out

    # ---------- 学习 ----------
    def _save(self, Z, Y, labels, mu, sd):
        np.savez_compressed(BUFFER, Z=Z, Y=Y, labels=np.array(labels, dtype=object), mu=mu, sd=sd)
        net = fit((Z - mu) / (sd + 1e-6), Y, len(labels), seed=len(labels))
        torch.save({"net": net, "labels": labels, "mu": mu, "sd": sd, "multilabel": True}, HEAD)
        self.net, self.labels = net, labels
        self.buffer = (Z, Y)
        return {"n_samples": int(len(Z)), "n_classes": len(labels)}

    def learn(self, path, labels, shots=10, start=None):
        """从一段录音学：labels 可以是 ['风'] 或 ['wind','rain']（多标签）。"""
        Zb, Yb = self.buffer
        if start is None:
            cs_all = chunks(load_wav8k(path))
            mid = len(cs_all) // 3            # 默认取中段，避开淡入/静音
            cs = cs_all[mid: mid + shots] or cs_all[:shots]
        else:
            cs = chunks(load_wav8k(path))[start: start + shots]
        embs = np.stack([self._embed(c) for c in cs]).astype(np.float32)
        Yb = ensure_cols(Yb, self.labels, labels)
        Y_new = np.zeros((len(embs), len(self.labels)), dtype=np.float32)
        Y_new[:, [self.labels.index(l) for l in labels]] = 1.0
        Z = np.vstack([Zb, embs])
        Y = np.vstack([Yb, Y_new])
        return self._save(Z, Y, list(self.labels), self.mu, self.sd)

    def learn_gust(self, path, env_class, shots=30, thr=0.55):
        """阵风挖掘：低频占比 ≥thr 的块标 {wind, env_class}，并配等量普通块。"""
        Zb, Yb = self.buffer
        cs = chunks(load_wav8k(path))
        shares = [low_share(c) for c in cs]
        gust = [c for c, s in zip(cs, shares) if s >= thr][:shots]
        normal = [c for c, s in zip(cs, shares) if 0.15 <= s < 0.30][:shots]
        if not gust:
            raise ValueError(f"{path} 里没有低频占比 ≥{thr} 的块，试着降低 thr")
        Yb = ensure_cols(Yb, self.labels, ["wind", env_class])
        wid, eid = self.labels.index("wind"), self.labels.index(env_class)
        Zg = np.stack([self._embed(c) for c in gust]).astype(np.float32)
        Yg = np.zeros((len(Zg), len(self.labels)), dtype=np.float32)
        Yg[:, wid] = 1.0
        Yg[:, eid] = 1.0
        parts_Z, parts_Y = [Zb, Zg], [Yb, Yg]
        if normal:
            Zn = np.stack([self._embed(c) for c in normal]).astype(np.float32)
            Yn = np.zeros((len(Zn), len(self.labels)), dtype=np.float32)
            Yn[:, eid] = 1.0
            parts_Z.append(Zn)
            parts_Y.append(Yn)
        return self._save(np.vstack(parts_Z), np.vstack(parts_Y),
                          list(self.labels), self.mu, self.sd)

    def reset(self):
        BUFFER.unlink(missing_ok=True)
        HEAD.unlink(missing_ok=True)
        return "已清空，回到 50 类基线"


if __name__ == "__main__":
    h = ContinualHead.load()
    print("类别数", len(h.classes()))
    print("缓存", h.stats()["n_samples"], "条")
    print(h.predict_wav(str(ROOT / "data" / "reeds_8k.wav"), n_chunks=2))
