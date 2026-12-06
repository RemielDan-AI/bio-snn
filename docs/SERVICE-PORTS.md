# 混合版本的服务端口：音频文件进，JSON 结果出

## 一、前置输入端口（三种方式都支持）

| 方式 | 用法 |
|---|---|
| **本地文件路径** | `POST /predict` body: `{"path": "D:/x.wav"}` |
| **原始音频字节** | `POST /predict`，`Content-Type: application/octet-stream`，body 就是文件内容 |
| **base64** | `POST /predict` body: `{"base64": "...", "suffix": ".wav"}` |

命令行也可直接跑：

```powershell
python dev/mixture_service.py --file runs/demo_mix_5s.wav --pretty
```

### 支持的音频格式

| 格式 | 解码方式 |
|---|---|
| wav / flac / ogg | `soundfile` |
| mp3 / m4a / 其它 | 自动回退到 `ffmpeg` |

读入后统一转成 **单声道 8 kHz float32**，自动峰值归一化。

### 长度处理

| 输入长度 | 行为 |
|---|---|
| ≤ 5 秒 | 单块推理 |
| > 5 秒 | **5 秒块、2.5 秒步长**（半重叠），逐块返回 + 汇总 |

## 二、后置结果返回端口（统一 JSON）

```json
{
  "ok": true,
  "model": "mixture-v18",
  "file": "runs/demo_mix_5s.wav",
  "duration_sec": 5.0,
  "sr": 8000,
  "rel": 0.9,
  "classes": ["rooster"],
  "scores": {"rooster": 0.626},
  "n_chunks": 1,
  "chunks": [
    {"start": 0.0, "end": 5.0, "classes": ["rooster"], "scores": {"rooster": 0.626}}
  ]
}
```

| 字段 | 含义 |
|---|---|
| `ok` | 成功与否 |
| `model` | 用的哪个模型 |
| `duration_sec` / `sr` | 音频元信息 |
| `rel` | 本次使用的相对阈值 |
| **`classes`** | **汇总后的候选类（按分数降序）** |
| **`scores`** | 每类的最高分 |
| `chunks` | 每个时间块的原始结果（长音频才有多个） |

## 三、HTTP 接口

| 方法 | 路径 | 说明 |
|---|---|---|
| GET | `/health` | 返回模型、采样率、块长 |
| POST | `/predict` | 三种输入方式之一，返回上面的 JSON |

启动：

```powershell
python dev/mixture_service.py --serve --port 8019
```

实测（三种输入方式结果一致）：

```
GET /health   → {"ok":true,"model":"mixture-v18","sr":8000,"chunk_sec":5.0,"hop_sec":2.5}
字节上传      → ok=True classes=['frog','footsteps','brushing_teeth','rain'] chunks=3
JSON+path     → ok=True classes=['frog','footsteps','brushing_teeth','rain'] rel=0.8
base64        → ok=True classes=['frog','footsteps','brushing_teeth','rain']
```

## 四、诚实说明：接口稳定，但混合识别本身仍弱

上面的 10 秒演示（dog+rain 接 clock_tick+sea_waves）实际报出了
`frog / footsteps / brushing_teeth / rain` —— **一个源都没报对**。

5 秒的 rooster+crackling_fire 在 `rel=0.9` 下只报了 rooster（漏了 crackling_fire）。

这和之前测的数字一致：**双源全对率只有 0.225**（rel=0.8）、三源完全不支持。

| 项 | 状态 |
|---|---|
| 输入端口 | ✅ 稳定（三种方式、格式自动识别、长音频自动切块） |
| 输出端口 | ✅ 稳定（结构固定、JSON 可序列化、带时间轴） |
| **识别准确率** | ⚠️ **混合任务本身仍是短板**（全对 0.225、三源不支持） |

**接口是好的，模型是弱的**——这点必须分清，避免误以为接口做好了识别就好了。

## 五、参数建议

| 目标 | rel |
|---|---|
| 少误报（默认） | **0.90**（单源平均只报 1.14 个） |
| 多召回 | 0.80（平均报 4.4 个，但单源会多报） |

## 六、已知限制

| 限制 | 说明 |
|---|---|
| 只训练过 2 源 | 3 源及以上基本失效 |
| 8 带能量表示 | 混合时 ≈ max(A,B)，弱源容易被盖住 |
| 阈值是启发式 | `rel` 不是校准过的概率 |
| 无 GPU 加速 | 单块 5 秒约 0.3~0.5 秒（CPU） |

## 复现

```powershell
# 命令行
python dev/mixture_service.py --file runs/demo_mix_5s.wav --pretty

# HTTP
python dev/mixture_service.py --serve --port 8019
```
