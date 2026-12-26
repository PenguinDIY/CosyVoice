# local/ — Windows + RTX 50 系自用部署层

本目录属于分支 **`penguindiy/local`**，在官方 [QwenAudio/CosyVoice](https://github.com/QwenAudio/CosyVoice)（原 FunAudioLLM/CosyVoice）基础上，提供一套可直接在 Windows + 50 系显卡跑起来的部署资产。

上游推理内核尽量保持原样，本分支的改动集中在三处：

1. **`webui.py`**（仓库根目录）— 修复与增强（含显存换出接入），详见 [`patches/webui-cosyvoice3.patch`](patches/webui-cosyvoice3.patch)；
2. **`local/`**（本目录）— 依赖清单、下载与启动脚本、验证脚本、部署文档，以及显存换出管理 `offload.py`；
3. **`cosyvoice/cli/frontend.py`** — 仅新增本地 wetext 资源解析：存在本地资源时直接从 FST 初始化，缺失时保持上游的 ModelScope 行为，详见 [`patches/frontend-wetext-local.patch`](patches/frontend-wetext-local.patch)。

## 分离启动（Fun-CosyVoice3-0.5B）

在项目根目录运行以下命令。日常使用只需要第一条，第二条按需在另一个窗口执行。

```powershell
.\local\start-runtime.ps1 -Port 50000
.\local\start-studio.ps1 -Port 50060 -RuntimeUrl http://127.0.0.1:50000 -IdleSeconds 600
```

- **Runtime** 仅在本机回环地址提供合成、健康检查、音色列表、显存管理和 API 测试台。沿用已保存音色、FP16 缓存、CUDA Graph 和真实预热，不构造音频特征提取器或加载 Gradio。`/api/health` 的 `mode` 为 `runtime`。`-VoiceFile` 可指定单独目录中的 `spk2info.pt`。
- **Studio** 打开 <http://127.0.0.1:50060/>，上传或录制已获授权的参考音频，填写逐字稿。可临时试听、跨语种、使用指令或保存音色。同名覆盖须再输入一次名称。仅首次提取时加载参考前端，合成通过本机 Runtime 完成。空闲默认 10 分钟自动退出，`-IdleSeconds 0` 禁用；关闭浏览器不等于退出进程。SoulMate 的「模块管理 → 合成」可单独启停 Studio、刷新列表和试听。
- **共享音色库**：仅 Runtime 写入音色文件。Studio 传递 safetensors 特征，不传模型路径或序列化 Python 对象；临时试听不入库。成功保存后立即发布到运行中的合成服务，不必重启。不要同时启动多个写入同一音色库的进程。两端须使用相同模型版本；仅供受信任的本机用户使用，不要反向代理内部控制和音色写入接口。
- **Full**：保留以下原有入口和 `/api/tts/upload`。Runtime 不接收原始参考音频，该接口返回 409；需要现有上传 API 或独立一体式界面时，请用 Full 代替 Runtime，不要让两个入口争用同一端口。

在 CosyVoice 环境执行 `python local/test_studio.py`；设置 `COSYVOICE_SPLIT_SMOKE=1` 后运行 `python local/test_split_services.py` 可在临时端口和临时音色库中完成真实双进程验证。

## 快速开始

```powershell
# 1. 获取代码（本分支）
git clone -b penguindiy/local https://github.com/PenguinDIY/CosyVoice.git
cd CosyVoice
git submodule update --init --recursive

# 2. 按 local/DEPLOY.md 第 4 章安装 Python 环境与依赖

# 3. 下载权重与 wetext 文本前端资源（权重约 5.05 GB + 资源约 13 MB）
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
| `download-model.ps1` | 增量下载权重与 wetext 本地资源，逐文件校验字节数 |
| `start-webui.ps1` / `.bat` | 启动器，自动定位 python / 模型 / wetext / ffmpeg |
| `add-defender-exclusions.ps1` | 添加 conda 环境、模型、torch、wetext 的 Windows Defender 排除（需管理员） |
| `test-tts.py` | 冒烟测试：加载模型 + 零样本克隆一句 |
| `test-instruct.py` | 验证方言 / 情感 / 语速指令 |
| `test-save-spk.py` | 验证音色保存与复用 |
| `api_routes.py` | 对外 HTTP API（挂载到 WebUI 同一 FastAPI 应用） |
| `api_tester.html` | 浏览器 API 测试台（`/api/tester`），可直接试听/流式播放/cURL 复制 |
| `test-api.py` | HTTP API 端到端测试（健康检查、各接口、测试台、错误分支） |
| `test-offload.py` | 显存换出端到端测试（换出、TTS 自动回载、手动加载/换出） |
| `test-stream.py` | 流式时延测量（TTFB vs 总耗时，校验 PCM/WAV 负载） |
| `test-webui-http.py` | 直连 Gradio 原生 API 的测试（返回 HLS，仅调试用） |
| `bench.py` | fp32 vs fp16 性能与显存对比 |
| `bench-stream.py` | 流式分块节奏基准（判断播放会不会断流） |
| `_env.py` | 共享路径解析（`COSYVOICE_ROOT` / `COSYVOICE_MODEL` 可覆盖） |
| `half.py` | 把 llm/flow/hift 权重转 fp16（真省显存，非 autocast） |
| `offload.py` | 显存/内存换出管理：可选的空闲自动换出、全屏游戏保护、手动换出/加载 |
| `patches/webui-cosyvoice3.patch` | `webui.py` 全部改动的补丁留档 |
| `patches/frontend-wetext-local.patch` | `cosyvoice/cli/frontend.py` 本地 wetext 加载改动的补丁留档 |

## 显存换出（打游戏时释放显卡）

默认启动后模型常驻显存约 1.7 GB（fp16）。为了打游戏时不占显卡，本分支提供手动换出与自动保护；**空闲自动换出默认关闭**，避免隔一段时间使用就要重新搬运模型：

- **空闲换出（可选，默认关闭）**：只有把 `-OffloadIdle` 或 `COSYVOICE_OFFLOAD_IDLE` 设为正数时才启用；达到空闲秒数后，把 `llm` / `flow` / `hift`、前端 `spk2info` 张量以及 speech tokenizer 的 onnxruntime CUDA 会话一起搬到内存并释放显存，下一次合成请求会自动搬回。WebUI 顶部有「释放显存 / 加载到显存 / 刷新显存状态」按钮，状态也会在 `/api/health` 的 `offload` 字段中返回。
- **游戏保护**：Windows 下检测到前台全屏窗口（排除终端/浏览器/播放器等常见非游戏程序）时立即换出，并在游戏退出前拒绝加载，避免合成请求重新抢占显卡。普通最大化窗口、窗口化游戏不会触发。

```powershell
# 可选：空闲 300s 后才换出
local\start-webui.ps1 -OffloadIdle 300

# 关闭全屏游戏保护（手动换出仍可用）
local\start-webui.ps1 -AvoidGaming 0
```

对应的环境变量是 `COSYVOICE_OFFLOAD_IDLE`（默认 `0`，即关闭空闲换出；设为正数启用）和 `COSYVOICE_AVOID_GAMING`（默认 `1`）。也可以手动调用 API：

```powershell
Invoke-RestMethod -Method Post http://127.0.0.1:50000/api/offload   # 立即释放显存
Invoke-RestMethod -Method Post http://127.0.0.1:50000/api/load      # 立即搬回显存
```

注意：

- 换出后权重仍在内存中，重新加载只是 H2D 拷贝，不需要读盘，但**下一次合成会多出一次加载时间**；
- 释放后 PyTorch 仍会保留约 200 MB 的 CUDA 上下文/显存碎片，这是进程级开销，无法在不重启进程的情况下完全清零；
- 游戏保护只在 Windows 且检测到**独占/无边框全屏**时生效；若游戏是普通窗口模式，请用 WebUI 按钮或 `POST /api/offload` 手动释放。用 `-AvoidGaming 0` 可完全关闭该保护（显存换出仍可用）。

## 目录布局假设

脚本默认如下布局，任一环节可用参数或环境变量覆盖：

```
<BASE>\
├─ CosyVoice\        <- 本仓库（local\ 的上一级）
├─ models\Fun-CosyVoice3-0.5B\
├─ models\wetext\
├─ outputs\
└─ tools\
   ├─ miniconda3\envs\cosyvoice\python.exe
   └─ ffmpeg\bin\
```

| 环境变量 | 作用 | 默认值 |
|---|---|---|
| `COSYVOICE_PY` | python.exe 路径 | `<BASE>\tools\...\python.exe` |
| `COSYVOICE_MODEL` | 模型目录 | `<BASE>\models\Fun-CosyVoice3-0.5B` |
| `COSYVOICE_WETEXT_DIR` | wetext 文本前端资源目录（中文/英文 FST 文件） | `<BASE>\models\wetext` |
| `COSYVOICE_ROOT` | 部署根目录 | 仓库的上一级 |
| `COSYVOICE_FFMPEG` | ffmpeg bin 目录 | `<BASE>\tools\ffmpeg\bin` |
| `COSYVOICE_OFFLOAD_IDLE` | 空闲多少秒后换出显存；`0` 关闭空闲换出 | `0` |
| `COSYVOICE_AVOID_GAMING` | 全屏游戏保护开关（`1` 开 / `0` 关） | `1` |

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
| POST | `/api/offload` | 立即把模型从显存换出到内存（默认等待进行中的合成结束） |
| POST | `/api/load` | 把模型加载回显存；游戏保护生效时可加 `?force=true` |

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

自检：`python local\test-api.py`（固定接口）、`python local\test-stream.py`（流式时延）、`python local\test-offload.py`（显存换出）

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
| 9 | 接入 `offload.py`：可选空闲自动换出（`--offload-idle` 默认 0，即关闭）、全屏游戏保护、手动换出/加载按钮与 API；新增 `--avoid-gaming` | 新功能：打游戏时释放显存 |

补丁可独立重放：

```powershell
git apply local\patches\webui-cosyvoice3.patch
git apply local\patches\frontend-wetext-local.patch
```

## cosyvoice/cli/frontend.py 改了什么

| 改动 | 性质 |
|---|---|
| wetext 初始化优先读取本地 `models\wetext`（或 `COSYVOICE_WETEXT_DIR`）的中英文 FST 文件，只有本地资源缺失时才回退到上游的 ModelScope 在线拉取 | 启动不再联网查询/下载文本前端资源；本地资源存在时行为与上游一致 |

## 与上游的差异一览

| 层面 | 差异 |
|---|---|
| 代码 | `webui.py` + `local/offload.py`（含新 API 与 WebUI 控件）+ `cosyvoice/cli/frontend.py`（仅本地 wetext 资源解析） |
| 依赖 | 42 → 32 项：torch 改 cu128、去掉 tensorrt/deepspeed/onnxruntime-gpu、whisper 单独装 |
| 模型文件 | 19 → 13 个（9.08 → 5.05 GB） |
| 环境 | 多要求 ffmpeg（含 ffprobe），用于流式播放 |
| 依赖 | `onnxruntime` 换成 `onnxruntime-gpu` 1.22.0，speech_tokenizer 快 12 倍 |
| 精度 | 默认 fp16 权重 + autocast：显存 1.71 GB（上游 3.33 GB），RTF 0.78 |
| 子模块 | Matcha-TTS 源码引用，不 pip 安装（避免 MSVC 编译） |

## 已知限制

- **文本前端资源**：`download-model.ps1` 会把 wetext 中英文 FST 资源下载到 `models\wetext`，启动时默认不再访问 ModelScope；若本地资源不完整则回退到在线拉取（被限流时数字/英文不会规整）。排查办法见 `DEPLOY.md` 9.1。
- **流式会卡顿**：本机 RTF ≈ 0.93，余量小。短文本建议关掉流式，长文本建议句子级流水线（见 9.2）。
- **无内置预置音色**：必须先复刻并保存一个音色，才会出现在「预训练音色」列表里。
- **显存换出后的首次请求会变慢**：模型要重新搬回显卡；游戏保护只识别全屏游戏，窗口化游戏需手动换出。释放后仍保留约 200 MB CUDA 上下文。
