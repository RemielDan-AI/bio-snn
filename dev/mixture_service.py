"""混合版本的对外接口：前置音频文件输入端口 + 后置结果返回端口。

两种用法：
  1) 命令行（本地文件 → JSON）
       python dev/mixture_service.py --file path/to/audio.wav
       python dev/mixture_service.py --file a.wav --rel 0.8 --pretty

  2) HTTP 服务（真正的「端口」）
       python dev/mixture_service.py --serve --port 8010
       POST /predict   body: {"path": "D:/x.wav", "rel": 0.9}
       或  POST /predict   body: 原始音频字节（Content-Type: application/octet-stream）
       GET  /health

返回结构（两个端口一致）：
{
  "ok": true,
  "model": "mixture-v20",
  "file": "...", "duration_sec": 10.0, "sr": 8000,
  "rel": 0.9,
  "classes": ["rain", "dog"],           ← 汇总（每类取最高分）
  "scores":  {"rain": 0.98, "dog": 0.73},
  "n_chunks": 3,
  "chunks": [{"start":0.0,"end":5.0,"classes":[...],"scores":{...}}, ...]
}
"""
from __future__ import annotations

import argparse
import io
import json
import sys
import tempfile
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "dev"))

SR_TARGET = 8000
CHUNK_SEC = 5.0
HOP_SEC = 2.5


# ---------------- 前置：音频文件输入 ----------------
def load_audio(path: str | Path, sr: int = SR_TARGET) -> np.ndarray:
    """读任意常见格式 → 单声道 float32 @ sr。支持 wav/flac/ogg（soundfile）与 mp3/m4a（ffmpeg）。"""
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"文件不存在: {p}")
    try:
        import soundfile as sf
        x, fs = sf.read(str(p), always_2d=False, dtype="float32")
    except Exception:
        x, fs = _load_with_ffmpeg(p)
    x = np.asarray(x, dtype=np.float32)
    if x.ndim > 1:
        x = x.mean(1)
    if fs != sr:
        g = np.gcd(int(sr), int(fs))
        from scipy.signal import resample_poly
        x = resample_poly(x, sr // g, int(fs) // g).astype(np.float32)
    m = np.abs(x).max()
    return x / (m + 1e-9) if m > 0 else x


def _load_with_ffmpeg(p: Path):
    import subprocess
    tmp = Path(tempfile.mkstemp(suffix=".wav")[1])
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", str(p),
                    "-ac", "1", "-ar", str(SR_TARGET), str(tmp)], check=True)
    from scipy.io import wavfile
    fs, x = wavfile.read(tmp)
    try:
        tmp.unlink(missing_ok=True)
    except Exception:
        pass
    if x.dtype != np.float32:
        x = x.astype(np.float32) / (np.iinfo(x.dtype).max + 1e-9)
    return x, fs


# ---------------- 推理：分块 + 汇总 ----------------
class MixtureService:
    def __init__(self, ckpt: Path | None = None):
        from mixture_predict import MixturePredictor
        self.mp = MixturePredictor(ckpt)
        self.version = Path(self.mp.config.get("model", "mixture-v20")).name if isinstance(self.mp.config, dict) else "mixture-v20"

    def predict_wav(self, wav: np.ndarray, rel: float = 0.90,
                    chunk_sec: float = CHUNK_SEC, hop_sec: float = HOP_SEC) -> dict:
        n = int(chunk_sec * SR_TARGET)
        step = int(hop_sec * SR_TARGET)
        dur = len(wav) / SR_TARGET
        if len(wav) <= n:
            o = self.mp.predict(wav, rel=rel)
            return {"classes": o["classes"], "scores": o["scores"],
                    "n_chunks": 1,
                    "chunks": [{"start": 0.0, "end": round(dur, 2),
                                "classes": o["classes"], "scores": o["scores"]}]}
        chunks, best = [], {}
        for s in range(0, len(wav) - n + 1, step):
            o = self.mp.predict(wav[s:s + n], rel=rel)
            chunks.append({"start": round(s / SR_TARGET, 2),
                           "end": round((s + n) / SR_TARGET, 2),
                           "classes": o["classes"], "scores": o["scores"]})
            for k, v in o["scores"].items():
                best[k] = max(best.get(k, 0.0), v)
        classes = [k for k, _ in sorted(best.items(), key=lambda x: -x[1])]
        return {"classes": classes, "scores": dict(sorted(best.items(), key=lambda x: -x[1])),
                "n_chunks": len(chunks), "chunks": chunks}

    def predict_file(self, path: str | Path, rel: float = 0.90) -> dict:
        wav = load_audio(path)
        r = self.predict_wav(wav, rel=rel)
        return {"ok": True, "model": "mixture-v20",
                "file": str(path), "duration_sec": round(len(wav) / SR_TARGET, 2),
                "sr": SR_TARGET, "rel": rel, **r}

    def predict_bytes(self, data: bytes, suffix: str = ".wav", rel: float = 0.90) -> dict:
        tmp = Path(tempfile.mkstemp(suffix=suffix)[1])
        tmp.write_bytes(data)
        try:
            return self.predict_file(tmp, rel=rel)
        finally:
            try:
                tmp.unlink(missing_ok=True)
            except Exception:
                pass   # Windows 上文件句柄未释放时会失败，不影响结果


# ---------------- 后置：HTTP 结果返回 ----------------
def serve(port: int, host: str = "127.0.0.1") -> None:
    from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

    svc = MixtureService()

    class H(BaseHTTPRequestHandler):
        def _send(self, code: int, obj: dict):
            body = json.dumps(obj, ensure_ascii=False).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, fmt, *args):
            pass

        def _read_body(self) -> bytes:
            te = (self.headers.get("Transfer-Encoding") or "").lower()
            if "chunked" in te:
                buf = bytearray()
                while True:
                    line = self.rfile.readline().strip()
                    if not line:
                        break
                    size = int(line.split(b";")[0], 16)
                    if size == 0:
                        self.rfile.readline()
                        break
                    buf += self.rfile.read(size)
                    self.rfile.readline()
                return bytes(buf)
            ln = int(self.headers.get("Content-Length", "0") or 0)
            if ln > 0:
                return self.rfile.read(ln)
            return self.rfile.read()   # 读到连接关闭

        def do_GET(self):
            if self.path.startswith("/health"):
                self._send(200, {"ok": True, "model": "mixture-v20", "sr": SR_TARGET,
                                 "chunk_sec": CHUNK_SEC, "hop_sec": HOP_SEC})
            else:
                self._send(404, {"ok": False, "error": "not found"})

        def do_POST(self):
            if not self.path.startswith("/predict"):
                self._send(404, {"ok": False, "error": "not found"})
                return
            try:
                raw = self._read_body()
                ctype = (self.headers.get("Content-Type") or "").lower()
                if "application/json" in ctype:
                    req = json.loads(raw.decode("utf-8"))
                    rel = float(req.get("rel", 0.90))
                    if "path" in req:
                        self._send(200, svc.predict_file(req["path"], rel=rel))
                    elif "base64" in req:
                        import base64
                        data = base64.b64decode(req["base64"])
                        self._send(200, svc.predict_bytes(data, suffix=req.get("suffix", ".wav"), rel=rel))
                    else:
                        self._send(400, {"ok": False, "error": "需要 path 或 base64"})
                else:
                    self._send(200, svc.predict_bytes(raw))
            except FileNotFoundError as e:
                self._send(404, {"ok": False, "error": str(e)})
            except Exception as e:
                import traceback
                traceback.print_exc()
                self._send(500, {"ok": False, "error": f"{type(e).__name__}: {e}"})

    print(f"混合识别服务已启动：http://{host}:{port}")
    print(f"  GET  /health")
    print(f"  POST /predict   {{\"path\": \"...\", \"rel\": 0.9}}  或原始音频字节")
    ThreadingHTTPServer((host, port), H).serve_forever()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--file", help="音频文件路径（本地推理）")
    ap.add_argument("--rel", type=float, default=0.90)
    ap.add_argument("--pretty", action="store_true")
    ap.add_argument("--serve", action="store_true", help="启动 HTTP 服务")
    ap.add_argument("--port", type=int, default=8010)
    ap.add_argument("--host", default="127.0.0.1")
    a = ap.parse_args()

    if a.serve:
        serve(a.port, a.host)
        return
    if not a.file:
        ap.error("需要 --file 或 --serve")
    svc = MixtureService()
    out = svc.predict_file(a.file, rel=a.rel)
    print(json.dumps(out, ensure_ascii=False, indent=2 if a.pretty else None))


if __name__ == "__main__":
    main()
