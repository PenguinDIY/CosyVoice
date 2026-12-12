# local/ — Windows + RTX 50 系自用部署层

本目录属于分支 **`penguindiy/local`**，在官方 [QwenAudio/CosyVoice](https://github.com/QwenAudio/CosyVoice)（原 FunAudioLLM/CosyVoice）基础上，提供一套可直接在 Windows + 50 系显卡跑起来的部署资产。

上游代码保持原样，本分支的全部改动集中在两处：

1. **`webui.py`**（仓库根目录）— 5 类修复与增强，详见 [`patches/webui-cosyvoice3.patch`](patches/webui-cosyvoice3.patch)；
2. **`local/`**（本目录）— 依赖清单、下载与启动脚本、验证脚本、部署文档。

推理内核（`cosyvoice/` 包）**未做任何修改**。

## 快速开始

```powershell
# 1. 获取代码（本分支）
git clone -b penguindiy/local https://github.com/PenguinDIY/CosyVoice.git
cd CosyVoice
git submodule update --init --recursive

# 2. 按 local/DEPLOY.md 第 4 章安装 Python 环境与依赖

# 3. 下载权重（约 5.05 GB，跳过 4 GB 用不到的文件）
powershell -NoProfile -ExecutionPolicy Bypass -File local\download-model.ps1

# 4. 启动（默认 fp16 权重，显存约 1.7 GB）
local\start-webui.bat
```

浏览器打开 <http://127.0.0.1:50000>，API 文档在 <http://127.0.0.1:50000/api/docs>，网页测试台在 <http://127.0.0.1:50000/api/tester>（同一进程、同一模型实例）。

完整步骤、性能基线、9 个已知问题与排查方法见 **[DEPLOY.md](DEPLOY.md)**。

## 目录内容

| 文件 | 作用 |
|---|---|
| `DEPLOY.md` | 完整部署文档（环境、步骤、验证、运维、排障） |
| `requirements-win.txt` | 改造后的依赖清单（去掉 torch 锁定等 11 项） |
| `download-model.ps1` | 增量下载权重，逐文件校验字节数 |
| `start-webui.ps1` / `.bat` | 启动器，自动定位 python / 模型 / ffmpeg |
| `test-tts.py` | 冒烟测试：加载模型 + 零样本克隆一句 |
| `test-instruct.py` | 验证方言 / 情感 / 语速指令 |
| `test-save-spk.py` | 验证音色保存与复用 |
| `api_routes.py` | 对外 HTTP API（挂载到 WebUI 同一 FastAPI 应用） |
| `api_tester.html` | 浏览器 API 测试台（`/api/tester`），可直接试听/流式播放/cURL 复制 |
| `test-api.py` | HTTP API 端到端测试（健康检查、各接口、测试台、错误分支） |
| `test-stream.py` | 流式时延测量（TTFB vs 总耗时，校验 PCM/WAV 负载） |
| `test-webui-http.py` | 直连 Gradio 原生 API 的测试（返回 HLS，仅调试用） |
| `bench.py` | fp32 vs fp16 性能与显存对比 |
| `bench-stream.py` | 流式分块节奏基准（判断播放会不会断流） |
| `_env.py` | 共享路径解析（`COSYVOICE_ROOT` / `COSYVOICE_MODEL` 可覆盖） |
| `half.py` | 把 llm/flow/hift 权重转 fp16（真省显存，非 autocast） |
| `patches/webui-cosyvoice3.patch` | `webui.py` 全部改动的补丁留档 |

## 目录布局假设

脚本默认如下布局，任一环节可用参数或环境变量覆盖：

```
<BASE>\
├─ CosyVoice\        <- 本仓库（local\ 的上一级）
├─ models\Fun-CosyVoice3-0.5B\
├─ outputs\
└─ tools\
   ├─ miniconda3\envs\cosyvoice\python.exe
   └─ ffmpeg\bin\
```

| 环境变量 | 作用 | 默认值 |
|---|---|---|
| `COSYVOICE_PY` | python.exe 路径 | `<BASE>\tools\...\python.exe` |
| `COSYVOICE_MODEL` | 模型目录 | `<BASE>\models\Fun-CosyVoice3-0.5B` |
| `COSYVOICE_ROOT` | 部署根目录 | 仓库的上一级 |
| `COSYVOICE_FFMPEG` | ffmpeg bin 目录 | `<BASE>\tools\ffmpeg\bin` |

若把仓库单独放在别处（如 `D:\src\CosyVoice`），显式指定即可：

```powershell
local\start-webui.ps1 -ModelDir D:\models\Fun-CosyVoice3-0.5B
$env:COSYVOICE_PY = 'C:\Miniconda3\envs\cosyvoice\python.exe'
```

## HTTP API

启动服务后，API 与 WebUI 同端口、同进程、共享同一个模型实例（不额外占显存）：

| 方法 | 路径 | 说明 |
|---|---|---|
| GET | `/api/health` | 健康检查 |
| GET | `/api/voices` | 已保存音色 |
| POST | `/api/tts` | 用已保存音色合成（支持流式） |
| POST | `/api/tts/upload` | 临时上传参考音频合成 |
| POST | `/v1/audio/speech` | OpenAI 兼容 |
| GET | `/api/tester` | 浏览器 API 测试台 |

不想手写 cURL 时，直接打开 <http://127.0.0.1:50000/api/tester>：WebUI 首页右上角也有「API 测试台 →」入口。可选已保存音色或拖入参考音频，切换 WAV/PCM、流式，页面会播放返回音频并记录每次请求的耗时与状态。测试台与 API 同源、同进程，不额外占显存。

```bash
curl -X POST http://127.0.0.1:50000/api/tts \
  -H 'Content-Type: application/json' \
  -d '{"text":"你好，世界","spk":"my_voice"}' -o out.wav
```

返回 24 kHz / 单声道 / 16-bit PCM 的 WAV。交互文档见 <http://127.0.0.1:50000/api/docs>。

**流式**：加 `"stream": true` 即边生成边推（HTTP chunked）。`"format": "pcm"` 返回裸 PCM_S16LE，
采样率见响应头 `X-Sample-Rate`，适合实时对话；默认 `wav` 用长度占位头（0xFFFFFFFF），ffmpeg 可解。

```bash
curl -N -X POST http://127.0.0.1:50000/api/tts \
  -H 'Content-Type: application/json' \
  -d '{"text":"实时测试","spk":"my_voice","stream":true,"format":"pcm"}' -o out.pcm
```

实测 53 字中文：非流式首字节 8.66 s，流式 **1.62 s**（总耗时不变）。

自检：`python local\test-api.py`（固定接口）、`python local\test-stream.py`（流式时延）

## webui.py 改了什么

| # | 改动 | 性质 |
|---|---|---|
| 1 | 自然语言控制改用 `inference_instruct2` | 修 bug：上游调的 `inference_instruct` 断言类名为 `CosyVoice`，在 CosyVoice3 上必崩 |
| 2 | prompt_text / instruct 自动补 `<\|endofprompt\|>` | 修 bug：漏掉会让 LLM 线程静默退出、页面永久等待 |
| 3 | 新增 `save_speaker` / `refresh_spk_choices` / `is_saved_zero_shot` | 新功能：音色持久化与下拉实时刷新 |
| 4 | 「预训练音色」分支区分已保存音色 / SFT 音色 | 新功能：复刻音色可复用，无需每次传音频 |
| 5 | 输入框标签改写、新增音色名称/保存/刷新控件 | 易用性 |
| 6 | `--dtype fp16/fp32`：默认 fp16，权重转半精度（峰值显存 1.71 GB，RTF 0.78） | 性能 |
| 7 | 固定 `torch → onnxruntime → gradio` 导入顺序 + `add_dll_directory` | 修 bug：否则 onnxruntime-gpu 导入崩溃 |
| 8 | WebUI 首页右上角增加「API 测试台 →」入口 | 易用性：一键跳转 `/api/tester` |

补丁可独立重放：

```powershell
git apply local\patches\webui-cosyvoice3.patch
```

## 与上游的差异一览

| 层面 | 差异 |
|---|---|
| 代码 | 仅 `webui.py`（+133 / −20），`cosyvoice/` 未改 |
| 依赖 | 42 → 32 项：torch 改 cu128、去掉 tensorrt/deepspeed/onnxruntime-gpu、whisper 单独装 |
| 模型文件 | 19 → 13 个（9.08 → 5.05 GB） |
| 环境 | 多要求 ffmpeg（含 ffprobe），用于流式播放 |
| 依赖 | `onnxruntime` 换成 `onnxruntime-gpu` 1.22.0，speech_tokenizer 快 12 倍 |
| 精度 | 默认 fp16 权重 + autocast：显存 1.71 GB（上游 3.33 GB），RTF 0.78 |
| 子模块 | Matcha-TTS 源码引用，不 pip 安装（避免 MSVC 编译） |

## 已知限制

- **文本前端可能缺失**：`wetext` 的中文 FST 资源需从 ModelScope 拉取，被限流时数字/英文不会规整。缓解办法见 `DEPLOY.md` 9.1。
- **流式会卡顿**：本机 RTF ≈ 0.93，余量小。短文本建议关掉流式，长文本建议句子级流水线（见 9.2）。
- **无内置预置音色**：必须先复刻并保存一个音色，才会出现在「预训练音色」列表里。
