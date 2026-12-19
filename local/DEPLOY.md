# Fun-CosyVoice3 本地部署文档

| 项目 | 内容 |
|---|---|
| 模型 | FunAudioLLM / Fun-CosyVoice3-0.5B-2512（阿里通义百聆，2025-12 发布） |
| 代码 | [QwenAudio/CosyVoice](https://github.com/QwenAudio/CosyVoice)（原 FunAudioLLM/CosyVoice）· 自用分支 [`penguindiy/local`](https://github.com/PenguinDIY/CosyVoice/tree/penguindiy/local) |
| 许可 | 代码 Apache-2.0，权重 Model Use License（可商用，详见第 11 章） |
| 部署方式 | 单机本地推理 + Gradio WebUI，可选 FastAPI HTTP 服务 |
| 验证环境 | Windows 11（10.0.26300）· RTX 5060 8GB · 驱动 610.93 · Python 3.10.22 |
| 文档版本 | v1.0（2026-12-11） |
| 实测状态 | 已跑通：零样本克隆、跨语种、自然语言控制、音色保存复用、流式播放 |

---

## 1. 方案概述

### 1.1 为什么选这套

Fun-CosyVoice3 是 0.5B 参数的生成式 TTS，基于 LLM + Flow Matching + 声码器三段式架构。相比同期的 Kokoro（82M，固定音色）和 GPT-SoVITS（需微调训练），它的定位是**零样本音色克隆**：

- 3 秒参考音频即可复刻音色，无需训练；
- 9 种语言、18 种中文方言，支持跨语种克隆（用普通话样本说粤语/日语）；
- 支持情感与语速的自然语言控制；
- 权重 Apache 系许可，商用门槛低。

选它而不选其他方案的关键理由在本文档第 9 章也有体现：**这些能力是"生成式"换来的，代价是偶发不稳定**，工程上必须配合文本切分与抽检。

### 1.2 能力清单

| 能力 | 支持 | 说明 |
|---|---|---|
| 零样本音色克隆 | ✅ | 3–30 秒参考音频 + 逐字稿 |
| 跨语种复刻 | ✅ | 只给音频，无需文本 |
| 方言合成 | ✅ | 17 种方言，靠 instruct 指令触发 |
| 情感/语速控制 | ✅ | 开心/生气/伤心/快/慢/大声/轻声 |
| 细粒度标签 | ✅ | `[laughter]` `[breath]` `[cough]` `<strong>` |
| 流式合成 | ✅ | 分块输出，实测首块 2.7–3.4 秒 |
| 内置预置音色 | ❌ | 本模型无 SFT 音色，必须自备参考音频 |
| 音色持久化 | ⚠️ | 需用本部署的「保存当前音色」功能（第 6.5 节） |
| 长文本 | ⚠️ | 单段建议 ≤200 字，需自行切句 |

### 1.3 性能基线（本机实测）

单卡 RTX 5060 8GB，24 kHz 输出，零样本模式：

| 指标 | 数值 |
|---|---|
| 模型加载（冷启动） | ≈ 50 秒 |
| 非流式 RTF（热） | **0.84**（6.04 s 音频耗时 5.06 s） |
| 非流式 RTF（首次） | 0.95（含 CUDA kernel 预热） |
| 峰值显存（fp16 权重，默认） | **1.71 GB** |
| 峰值显存（fp32 权重） | 3.33 GB |
| RTF（fp16 权重） | 0.78 |
| 流式首块延迟 | 2.69–3.40 秒 |
| 流式整体 RTF | ≈ 0.93（余量仅 7%，见 9.2） |

结论：**8GB 显存绰绰有余**，同时开浏览器、IDE 无压力；但**算力余量很小**，这是流式卡顿的根源。

---

## 2. 环境要求

### 2.1 硬件

| 项 | 最低 | 推荐 | 本机 |
|---|---|---|---|
| GPU | 6 GB 显存（fp32 非流式） | 8 GB 以上 | RTX 5060 8GB |
| 架构 | sm_75 及以上 | sm_89 / sm_120 | sm_120 (12.0) |
| 内存 | 16 GB | 32 GB | — |
| 磁盘 | 20 GB 可用 | 40 GB | 455 GB 可用 |

> **50 系显卡（Blackwell, sm_120）是本次部署的关键约束**：必须用 CUDA 12.8 编译的 PyTorch，且版本 ≥ 2.7。官方 `requirements.txt` 锁定 `torch==2.3.1+cu121`，直接安装会报 `no kernel image is available` 或进程崩溃。第 4.2 节已处理。

### 2.2 软件

| 组件 | 版本 | 备注 |
|---|---|---|
| 操作系统 | Windows 10 1809+ / Windows 11 | 本文档按 Windows 编写 |
| NVIDIA 驱动 | ≥ 570（支持 CUDA 12.8） | 本机 610.93 |
| Python | **3.10** | 3.11/3.12 部分依赖无轮子，勿用 |
| 包管理 | Miniconda（便携安装） | 需要 conda 管理 pynini 类二进制包 |
| Git | 2.x | 拉取仓库与子模块 |
| ffmpeg | 含 **ffprobe** | Gradio 流式播放必需，见 9.5 |
| onnxruntime-gpu | 1.22.0 | speech_tokenizer 走 GPU 快 12 倍；CPU 版见 9.10 |

**不需要**：Visual Studio Build Tools、CUDA Toolkit、cuDNN 手动安装（torch 轮子自带）。

### 2.3 网络与镜像源（重要）

国内直连 PyPI / GitHub 很慢，但**本机开着系统代理时反而更慢**——这是本次部署踩的最大的坑：

> Windows 注册表 `HKCU\...\Internet Settings` 里配了 `127.0.0.1:7897`，pip 和 requests 会自动读取并走代理。代理节点对国内镜像做了限速，**阿里云源实测只有 350 KB/s**。设置 `NO_PROXY=*` 后同源恢复到 30–40 MB/s。

推荐配置：

| 用途 | 源 | 实测速度 |
|---|---|---|
| pip | `https://pypi.tuna.tsinghua.edu.cn/simple/` | 30 MB/s |
| 模型权重 | ModelScope 直连 | 40 MB/s |
| GitHub 仓库 | 直连（curl/git 不读系统代理） | 可用 |
| HuggingFace | `hf-mirror.com` | 备用 |

代理只用于真正需要翻墙的资源（如当前 ffmpeg 的 GitHub Release）。参见 9.4。

---

## 3. 部署架构

### 3.1 目录结构

```
<BASE>\                        部署根目录（任意位置）
├─ CosyVoice\                 本仓库（git clone 得到，含 local/）
│  ├─ webui.py                已打补丁
│  ├─ cosyvoice\              推理内核（仅 frontend.py 增加本地 wetext 资源解析）
│  ├─ third_party\Matcha-TTS\
│  └─ local\                  本分支的部署资产
│     ├─ DEPLOY.md            本文档
│     ├─ requirements-win.txt
│     ├─ download-model.ps1
│     ├─ start-webui.ps1 / .bat
│     ├─ test-*.py  bench*.py
│     ├─ _env.py
│     └─ patches\webui-cosyvoice3.patch
│           patches\frontend-wetext-local.patch
├─ models\Fun-CosyVoice3-0.5B\   权重 5.05 GB
│  ├─ llm.pt  flow.pt  hift.pt
│  ├─ speech_tokenizer_v3.onnx  campplus.onnx
│  ├─ CosyVoice-BlankEN\
├─ models\wetext\              文本前端 FST 资源（本地加载，运行期不联网）
│  ├─ cosyvoice3.yaml  configuration.json
│  └─ spk2info.pt            保存的自定义音色
├─ outputs\                   生成的 wav
└─ tools\                     运行时（不进 Git）
   ├─ miniconda3\envs\cosyvoice\   Python 3.10 + torch 2.8.0+cu128
   └─ ffmpeg\bin\                  ffmpeg / ffprobe
```

**设计原则**：所有依赖收敛在 `<BASE>` 内，不污染系统 PATH、不装全局 Python，整个目录可打包迁移（`tools\miniconda3\envs` 在别的机器上需重建，见 8.3）。

### 3.2 组件关系

```
浏览器 ──HTTP──> Gradio WebUI (webui.py, 端口 50000)
                       │
                       ├─ CosyVoiceFrontEnd  文本规整 + 特征提取（wetext / onnx）
                       ├─ CosyVoice3Model    LLM 生成 speech token（GPU）
                       │    └─ Flow (CFM)   token → mel（GPU）
                       │         └─ HiFT     mel → 24kHz wav（GPU）
                       └─ ffmpeg            流式播放时转 HLS 分片（CPU）
```

### 3.3 磁盘占用

| 目录 | 大小 |
|---|---|
| `tools\miniconda3\envs\cosyvoice` | 8.32 GB |
| `models` | 5.05 GB |
| `tools\miniconda3\pkgs`（conda 缓存，可删） | 1.13 GB |
| `tools\ffmpeg` | 0.49 GB |
| `CosyVoice` + `local` + `outputs` | < 0.05 GB |
| **合计** | **约 15 GB** |

---

## 4. 部署步骤（从零开始）

以下命令均在 **PowerShell**（非管理员）下执行，无需提权。

### 4.0 前置检查

```powershell
nvidia-smi --query-gpu=name,memory.total,driver_version,compute_cap --format=csv
# 期望看到 compute_cap 12.0（50 系）或 8.9（40 系）
(Get-PSDrive C).Free / 1GB   # 需 > 20
```

### 4.1 安装 Miniconda（便携，静默）

```powershell
$tools = '<BASE>\tools'
New-Item -ItemType Directory -Force $tools | Out-Null
curl.exe -L -o "$tools\miniconda.exe" `
  'https://mirrors.tuna.tsinghua.edu.cn/anaconda/miniconda/Miniconda3-latest-Windows-x86_64.exe'

Start-Process "$tools\miniconda.exe" -Wait -ArgumentList `
  '/InstallationType=JustMe','/RegisterPython=0','/AddToPath=0','/S','/D=<BASE>\tools\miniconda3'
```

配置国内源（写入 `~\.condarc`）：

```yaml
channels:
  - defaults
show_channel_urls: true
default_channels:
  - https://mirrors.tuna.tsinghua.edu.cn/anaconda/pkgs/main
  - https://mirrors.tuna.tsinghua.edu.cn/anaconda/pkgs/r
```

创建环境：

```powershell
$conda = '<BASE>\tools\miniconda3\Scripts\conda.exe'
& $conda create -n cosyvoice python=3.10 -y
$py = '<BASE>\tools\miniconda3\envs\cosyvoice\python.exe'
& $py -c "import sys; print(sys.version)"    # 期望 3.10.x
```

### 4.2 安装 PyTorch（cu128，关键步骤）

```powershell
$env:NO_PROXY = '*'
& $py -m pip install --no-cache-dir torch==2.8.0 torchaudio==2.8.0 `
    --index-url https://download.pytorch.org/whl/cu128
```

**必须验证**：

```powershell
& $py -c "import torch; print(torch.__version__); print(torch.cuda.is_available()); print(torch.cuda.get_arch_list())"
```

期望输出包含 `2.8.0+cu128`、`True`，且 `arch_list` 里有 `sm_120`。缺任一项，后续必然失败。

### 4.3 获取代码

本分支已包含全部补丁与脚本，直接克隆：

```powershell
$env:NO_PROXY = '*'
git clone -b penguindiy/local https://github.com/PenguinDIY/CosyVoice.git <BASE>\CosyVoice
cd <BASE>\CosyVoice
git submodule update --init --recursive
```

若子模块 `Matcha-TTS` 拉取缓慢，可直接下载 zip 解压到 `third_party\Matcha-TTS`：

```powershell
curl.exe -L -o matcha.zip https://codeload.github.com/shivammehta25/Matcha-TTS/zip/refs/heads/main
Expand-Archive matcha.zip -DestinationPath .
# 将 Matcha-TTS-main\* 复制到 CosyVoice\third_party\Matcha-TTS\
```

> **不要 `pip install Matcha-TTS`**：它需要编译 C 扩展（MSVC），而 CosyVoice 只是把该目录加进 `sys.path`，源码引用即可。
>
> 以 zip 方式放置时子模块不会锁定 commit（`git submodule status` 显示 `-`），要求可复现时请坚持用 `git submodule update`。

### 4.4 安装依赖

**不要直接用官方 `requirements.txt`**，它有三处会失败：`torch==2.3.1`（不支持 sm_120）、`onnxruntime`（CPU 版，无法启用 CUDAExecutionProvider）、`openai-whisper`（新版 setuptools 缺 `pkg_resources`）。注：`onnxruntime-gpu` 在 Windows 有可用的 cp310 轮子，本分支已改用 GPU 版，见 4.4 附注。

使用 `local\requirements-win.txt`（已剔除上述三项并保留其余版本锁定），然后单独处理：

```powershell
$env:NO_PROXY = '*'
$idx = '-i','https://pypi.tuna.tsinghua.edu.cn/simple/','--trusted-host','pypi.tuna.tsinghua.edu.cn'

# 1) 主依赖
& $py -m pip install --no-cache-dir @idx -r <BASE>\local\requirements-win.txt

# 2) whisper：setuptools<81 才有 pkg_resources
& $py -m pip install @idx "setuptools<81"
& $py -m pip install --no-build-isolation @idx openai-whisper==20231117 --no-deps
& $py -m pip install @idx tiktoken

# 3) Matcha-TTS：源码引用，勿 pip 安装
```

**关于 pynini**：官方 README 要求 `conda install pynini`，那是给旧版 `WeTextProcessing` 用的。当前版本已改用 `wetext`（kaldifst 后端），**不需要 pynini，也不需要 MSVC**，这是 Windows 部署最大的简化。

**关于 onnxruntime-gpu**：`speech_tokenizer_v3.onnx` 是本流程最重的 CPU 环节，实测 GPU 比 CPU 快 12 倍（0.40 s → 0.03 s）：

```powershell
& $py -m pip uninstall -y onnxruntime
& $py -m pip install -i https://pypi.tuna.tsinghua.edu.cn/simple/ onnxruntime-gpu==1.22.0
```

装完必须保证 **torch → onnxruntime → gradio** 的导入顺序，否则 import 会报
`ImportError: DLL load failed ... 初始化例程失败`（原因见 9.11）。本分支的 `webui.py` 已固定该顺序。

### 4.5 下载模型权重与 wetext 资源

完整仓库 9.3 GB，推理只需 5.05 GB。`local\download-model.ps1` 会跳过 `llm.rl.pt`（1.9 GB，RL 版）、`speech_tokenizer_v3.batch.onnx`（0.9 GB）、`flow.decoder.estimator.fp32.onnx`（1.3 GB，TensorRT 用）。同一脚本还会把 wetext 中英文 FST 资源下载到 `<BASE>\models\wetext\`，这样启动时不再访问 ModelScope。

```powershell
powershell -NoProfile -ExecutionPolicy Bypass -File <BASE>\local\download-model.ps1
```

> 注意必须用 `powershell.exe -File` 调用：本机执行策略禁止直接运行 `.ps1`，且 `& script.ps1` 形式会被拦截。

脚本会逐个文件校验字节数，任一文件大小不符即报错。

### 4.6 安装 ffmpeg

需要**同时提供 `ffprobe.exe`**——Gradio 通过 pydub → ffprobe 解析音频头，只装 ffmpeg 仍会报 `FileNotFoundError`。

```powershell
# 通过 pip 拿一份静态 ffmpeg（无需代理）
& $py -m pip install imageio-ffmpeg
& $py -c "import imageio_ffmpeg,shutil; print(imageio_ffmpeg.get_ffmpeg_exe())"
```

但 imageio 版本**不含 ffprobe**。完整做法是下载 [BtbN/FFmpeg-Builds](https://github.com/BtbN/FFmpeg-Builds/releases) 的 `ffmpeg-master-latest-win64-gpl.zip`（约 197 MB，走代理），解压后把 `bin\` 放到 `tools\ffmpeg\bin\`：

```powershell
curl.exe -L -x http://127.0.0.1:7897 --retry 5 -o ffmpeg.zip `
  https://github.com/BtbN/FFmpeg-Builds/releases/download/latest/ffmpeg-master-latest-win64-gpl.zip
tar.exe -xf ffmpeg.zip -C .
# 复制 ffmpeg-master-latest-win64-gpl\bin → tools\ffmpeg\bin
```

> **不要用 `curl -C -` 续传中断过的 zip**：会产生长度正确但内容损坏的包，`tar` 报 `Damaged Zip archive`。中断就删掉重下。

### 4.7 应用 WebUI 与 frontend 补丁

官方 `webui.py` 在 Fun-CosyVoice3 上有 4 处不可用，本部署已修复。重新部署时应用补丁：

```powershell
git -C <repo> apply local\patches\webui-cosyvoice3.patch
git -C <repo> apply local\patches\frontend-wetext-local.patch
```

`webui-cosyvoice3.patch` 内容见第 10 章；`frontend-wetext-local.patch` 只让 wetext 优先使用本地资源，缺失时保持上游行为。**不应用补丁的后果**：自然语言控制模式必然报错、无法保存音色、流式播放报错。

### 4.8 启动

```powershell
<repo>\local\start-webui.bat
# 或指定端口
<repo>\local\start-webui.bat 50001

# 显存换出：可选开启，例如空闲 300s 后释放、关闭游戏保护
<repo>\local\start-webui.ps1 -OffloadIdle 300 -AvoidGaming 0
```

浏览器访问 `http://127.0.0.1:50000`。首次启动约 20–60 秒（导入 PyTorch/加载权重，取决于磁盘与杀毒扫描；文本前端资源已改为本地加载）。空闲自动换出默认关闭（`-OffloadIdle 0`）；需要时把 `-OffloadIdle` 设为正数，检测到全屏游戏时仍会立即换出，详见 8.6。

### 4.9 添加 Windows Defender 排除（可选，推荐）

首次启动的耗时大头之一是杀毒软件扫描 Python 依赖和模型文件。可以用脚本把关键目录加入 Defender 排除：

```powershell
powershell -NoProfile -ExecutionPolicy Bypass -File <repo>\local\add-defender-exclusions.ps1
```

脚本会请求管理员权限（UAC），添加 conda 环境、Fun-CosyVoice3 模型目录、torch 目录与 `models\wetext` 四个排除路径。

---

## 5. 验证

### 5.1 环境自检

```powershell
<BASE>\tools\miniconda3\envs\cosyvoice\python.exe -c @"
import sys
sys.path.insert(0, r'<repo>')
sys.path.insert(0, r'<repo>\third_party\Matcha-TTS')
import torch, torchaudio, numpy, onnxruntime, wetext, gradio, transformers
from cosyvoice.cli.cosyvoice import AutoModel
print('imports OK')
print('torch', torch.__version__, 'cuda', torch.cuda.is_available())
print('arch', 'sm_120' in torch.cuda.get_arch_list())
"@
```

### 5.2 命令行冒烟测试

```powershell
$env:PYTHONUTF8='1'
& $py <repo>\local\test-tts.py
```

期望：输出 `outputs\smoke_0.wav`，日志含 `peak VRAM 3.3 GB`、`rtf 0.8x`、末尾 `OK`。

### 5.3 Web 端验证

1. 打开页面，选「3s 极速复刻」；
2. 上传任意 3–15 秒中文音频，填写逐字稿；
3. 顶部「输入合成文本」填任意句子，点生成；
4. 应听到与参考音频音色一致的新语音。

也可用脚本直连后端验证（绕过浏览器）：

```powershell
& $py <repo>\local\test-webui-http.py
```

### 5.4 性能基线

```powershell
& $py <repo>\local\bench.py          # fp32 vs fp16
& $py <repo>\local\bench-stream.py   # 流式分块节奏
```

对照第 1.3 节数值，偏差 >30% 说明显存被占用或驱动异常。

---

### 5.5 精度与显存

默认以 **fp16 权重**运行（`--dtype fp16`），实测对比：

| 配置 | 峰值显存 | RTF | 说明 |
|---|---|---|---|
| fp32 权重，无 autocast | 3.33 GB | 0.84 | 上游默认 |
| fp32 权重 + autocast | 4.20 GB | 0.97 | **反直觉：更费显存** |
| **fp16 权重 + autocast** | **1.71 GB** | **0.78** | 本分支默认 |

> **为什么上游的 `fp16=True` 不省显存**：它只开 `torch.cuda.amp.autocast`，权重仍是 fp32 常驻；autocast 额外产生 fp16 权重副本与更大的 kernel workspace，所以显存反而上升。要真省必须把模块自身转半精度——本分支的 `local/half.py` 就是做这件事，且**必须同时保留 autocast**，否则前端产出的 fp32 特征与 fp16 权重做 matmul 会报 dtype 不匹配。

切换方式：

```powershell
# 默认 fp16
local\start-webui.bat
# 回退原始精度
local\start-webui.bat -Dtype fp32
# 或直接给 webui.py
& $py webui.py --port 50000 --model_dir <模型> --dtype fp32
```

音质影响：fp16 与 fp32 在同一随机种子下用 whisper-small 转写比对，字符错误率处于同一量级（16% vs 12%，单句差异含采样随机性）。若用于对音质极敏感的成品配音，建议用 `--dtype fp32` 并人工抽检。

## 6. 使用指南

### 6.1 四种模式

| 模式 | 输入 | 用途 |
|---|---|---|
| **3s 极速复刻** | 参考音频 + 逐字稿 + 合成文本 | 克隆音色说新句子，最常用 |
| **跨语种复刻** | 参考音频 + 合成文本 | 用普通话样本说粤语/英语/日语 |
| **自然语言控制** | 参考音频 + instruct 指令 + 合成文本 | 方言、情感、语速、角色风格 |
| **预训练音色** | 选择已保存音色 + 合成文本 | 复用复刻过的音色，无需再传音频 |

> 本模型**没有内置预置音色**，「预训练音色」列表初始为空，需先用 6.5 节保存音色后才会出现内容。

### 6.2 参考音频规范

| 项 | 要求 |
|---|---|
| 容器/编码 | **wav 最优**；mp3/flac/ogg/aiff 可读；**m4a/aac/amr 不可读** |
| 采样率 | **≥ 16000 Hz**，低于则 assert 失败（44.1k/48k 会自动重采样） |
| 声道 | 单声道或立体声均可，自动取均值 |
| 时长 | **3–30 秒，10–15 秒最佳** |
| 内容 | 单人、无 BGM、无混响、无他人插话；首尾静音尽量裁掉 |

微信/QQ 语音是 AMR/SILK 编码，需先转 wav。老手机 8 kHz 录音必须重采样。

### 6.3 prompt_text 规范（最容易出错）

必须满足两条：

1. **与参考音频逐字一致**，包括"嗯""啊"等语气词；
2. **加固定前缀**：

```
You are a helpful assistant.<|endofprompt|>希望你以后能够做的比我还好呦。
```

前缀后面才是音频的真实内容。本部署的 WebUI **已自动补前缀**（见 10.2），Python API 调用时必须自己带。

> **严重**：漏掉 `<|endofprompt|>` 时，LLM 线程会抛 `AssertionError` 后静默死亡，主线程永久等待 token——表现为**页面一直转圈、GPU 占用 1%**，不报错。见 9.3。

### 6.4 instruct 指令清单

仅「自然语言控制」模式生效。格式 `You are a helpful assistant. <指令><|endofprompt|>`（WebUI 自动补全，只需填 `<指令>`）。

| 类别 | 可用指令 |
|---|---|
| 方言（17 种） | 广东、东北、甘肃、贵州、河南、湖北、湖南、江西、闽南、宁夏、山西、陕西、山东、上海、四川、天津、云南 |
| 音量 | 尽可能大声 / 非常轻柔 |
| 语速 | 尽可能慢 / 尽可能快 |
| 情感 | 非常开心 / 非常伤心 / 非常生气 |
| 角色 | 小猪佩奇风格 / 机器人方式 |

instruct 只控制"怎么说"，**不控制"谁在说"**——音色永远来自参考音频。

### 6.5 保存与复用音色

1. 选「3s 极速复刻」，上传音频 + 填逐字稿；
2. 在「音色名称」框填名字（如 `my_voice`）；
3. 点「**保存当前音色**」；
4. 切到「预训练音色」，下拉框选中该音色，直接生成。

要点：

- 保存在 `models\Fun-CosyVoice3-0.5B\spk2info.pt`，**只存特征不存原始音频**，每个音色约 57–240 KB；
- 同名再保存 = **覆盖更新**；
- 迁移时拷贝 `spk2info.pt` 即可；
- 想用「已保存音色 + 方言指令」目前不支持（instruct2 与缓存 prompt_text 冲突），需现场传音频。

### 6.6 长文本

单段建议 ≤200 字。长文按句号切分后逐段合成再拼接，避免生成式模型偶发漏字/重复。

---

## 7. 接口集成

本分支在 `webui.py` 启动时把 HTTP API 挂到**同一个进程、同一个 FastAPI 应用**上，因此：

- 与 WebUI **共享同一个模型实例**，不额外占显存（实测前后都是 4.4 GB）；
- 无跨进程序列化开销；
- 关掉 UI 不影响 API，反之亦然。

启动方式和以前一样（`local\start-webui.bat`），API 与 WebUI 同端口：

| 地址 | 内容 |
|---|---|
| `http://127.0.0.1:50000/` | WebUI |
| `http://127.0.0.1:50000/api/docs` | Swagger 交互文档 |
| `http://127.0.0.1:50000/api/openapi.json` | OpenAPI 描述 |
| `http://127.0.0.1:50000/api/tester` | 浏览器 API 测试台 |

### 7.1 端点

| 方法 | 路径 | 说明 |
|---|---|---|
| GET | `/api/health` | 健康检查：模型目录、采样率、可用音色、GPU |
| GET | `/api/voices` | 已保存音色列表 |
| POST | `/api/tts` | 用已保存音色合成（最快路径），支持 `stream` / `format` |
| POST | `/api/tts/upload` | 临时上传参考音频，支持 zero_shot / cross_lingual / instruct，支持流式 |
| POST | `/v1/audio/speech` | OpenAI 兼容格式 |
| POST | `/api/offload` | 立即把模型换出到内存、释放显存（默认等待进行中的请求结束；`?wait=false` 立即判断，忙则 409） |
| POST | `/api/load` | 把模型加载回显存；游戏保护生效时返回 503，除非加 `?force=true` |

`GET /api/health` 的 `offload` 字段包含换出状态、空闲时间、活动请求数、游戏保护状态和 PyTorch 已分配显存，可用于在面板上判断当前模型是在显卡还是内存里。

所有合成接口直接返回 **24 kHz / 单声道 / 16-bit PCM** 的 WAV，`Content-Type: audio/wav`。

### 7.2 用已保存音色（推荐）

```bash
curl -X POST http://127.0.0.1:50000/api/tts \
  -H 'Content-Type: application/json' \
  -d '{"text":"要合成的文本","spk":"my_voice","speed":1.0}' \
  -o out.wav
```

```python
import requests
r = requests.post("http://127.0.0.1:50000/api/tts",
                  json={"text": "要合成的文本", "spk": "my_voice"}, timeout=120)
open("out.wav", "wb").write(r.content)
```

响应体就是 WAV 字节，无需二次解析。音色不存在时返回 404 并列出可用音色。

### 7.3 临时上传参考音频

```bash
curl -X POST http://127.0.0.1:50000/api/tts/upload \
  -F "text=要合成的文本" \
  -F "prompt_wav=@reference.wav" \
  -F "prompt_text=参考音频里的原话" \
  -F "mode=zero_shot" \
  -o out.wav
```

| 表单字段 | 说明 |
|---|---|
| `text` | 必填，要合成的文本 |
| `prompt_wav` | 必填，参考音频（≥16 kHz，3–30 秒） |
| `prompt_text` | `zero_shot` 必填，参考音频逐字稿；**无需手写 `<\|endofprompt\|>` 前缀**，服务端自动补 |
| `instruct` | `instruct` 模式必填，如「请用四川话表达。」，前缀同样自动补 |
| `mode` | `zero_shot`（默认）/ `cross_lingual` / `instruct` |
| `speed` | 语速，默认 1.0 |

`cross_lingual` 不需要 `prompt_text`；`instruct` 需要 `instruct`。

### 7.4 OpenAI 兼容

```python
from openai import OpenAI
client = OpenAI(base_url="http://127.0.0.1:50000/v1", api_key="not-needed")
audio = client.audio.speech.create(
    model="fun-cosyvoice3", voice="my_voice", input="要合成的文本", response_format="wav")
audio.write_to_file("out.wav")
```

`voice` 填已保存的音色名；填 `default` 或留空则用列表第一个。目前只支持 `response_format=wav`。

### 7.5 流式输出（实时对话）

两个参数控制：

| 参数 | 取值 | 说明 |
|---|---|---|
| `stream` | `false`（默认）/ `true` | `true` 时用 HTTP chunked 边生成边推 |
| `format` | `wav`（默认）/ `pcm` | `pcm` 为裸 PCM_S16LE，低延迟场景首选 |

```bash
# 流式裸 PCM：首块到达即可送播放器/声卡
curl -N -X POST http://127.0.0.1:50000/api/tts \
  -H 'Content-Type: application/json' \
  -d '{"text":"实时对话测试","spk":"my_voice","stream":true,"format":"pcm"}' \
  -o out.pcm
```

响应头携带解码所需信息，客户端不必再问：

```
x-sample-rate: 24000
x-channels: 1
x-bit-depth: 16
x-audio-format: pcm_s16le
content-type: audio/L16
transfer-encoding: chunked
x-accel-buffering: no
```

实测（53 字中文，同一模型实例）：

| 模式 | 首字节 | 总耗时 |
|---|---|---|
| wav 非流式 | 8.66 s | 8.66 s |
| wav 流式 | **1.62 s** | 8.78 s |
| pcm 流式 | 3.50 s | 8.86 s |

**流式 WAV** 的头里 `RIFF`/`data` 长度填 `0xFFFFFFFF`（长度未知），ffmpeg/ffprobe 可正常解码，`soundfile` 等严格解析器会报错——需要后者时请用 `pcm`。

客户端边收边播：

```python
import requests, pyaudio
p = pyaudio.PyAudio()
stream = p.open(format=pyaudio.paInt16, channels=1, rate=24000, output=True)
with requests.post("http://127.0.0.1:50000/api/tts", stream=True, timeout=300, json={
        "text": "实时对话测试", "spk": "my_voice", "stream": True, "format": "pcm"}) as r:
    for chunk in r.iter_content(chunk_size=4096):
        stream.write(chunk)          # 收一块播一块，不必等整句
stream.stop_stream(); stream.close(); p.terminate()
```

**注意事项**：

- 流式粒度由模型分块决定，实测块长 1.4–4 秒，不是逐字流；想更细需改 `cli/model.py` 的 `token_hop_len`。
- 本机 RTF ≈ 0.93，播放侧余量小，长文本可能追不上（WebUI 的卡顿同源，见 9.2）。
- 单实例模型有全局锁，多路并发会排队；做多会话机器人时建议每路先做句子切分，短句快返回。
- 客户端断开时生成会中止（生成器被回收），不会留下半截任务占着 GPU。

### 7.6 Python 进程内调用

不经 HTTP，直接调用内核门面接口，适合同进程批处理：

```python
import sys
sys.path.insert(0, r"<repo>")
sys.path.insert(0, r"<repo>\third_party\Matcha-TTS")
import torchaudio
from cosyvoice.cli.cosyvoice import AutoModel

tts = AutoModel(model_dir=r"<BASE>\models\Fun-CosyVoice3-0.5B")
PT = "You are a helpful assistant.<|endofprompt|>希望你以后能够做的比我还好呦。"

for i, out in enumerate(tts.inference_zero_shot("要合成的文本", PT, r"参考音频.wav", stream=False)):
    torchaudio.save("out_%d.wav" % i, out["tts_speech"], tts.sample_rate)
```

其它入口：`inference_cross_lingual(text, prompt_wav)`、`inference_instruct2(text, instruct, prompt_wav)`、`inference_zero_shot(text, "", "", zero_shot_spk_id="my_voice")`。

> **必须带 `<|endofprompt|>`**：`instruct2` 和 `zero_shot` 的文本参数都要带，缺失时 LLM 线程会静默退出、主线程永久等待（见 9.3）。HTTP API 已自动补，进程内调用要自己保证。

### 7.7 不推荐的两种方式

**Gradio 原生 API**（`/gradio_api/call/generate_audio`）：能用，但输出组件为流式，返回的是 HLS 播放列表（`playlist.m3u8`）而非 wav，需要二次拼接。除非要驱动网页本身，否则用 7.1 的接口。

**官方 `runtime/python/fastapi/server.py`**：在 CosyVoice3 上不可用——它把上传音频先 `load_wav()` 成张量再传给 `inference_zero_shot`，而前端会再执行一次 `load_wav()`，抛 `TypeError: Invalid file: tensor(...)`；另外 `inference_sft` / `inference_instruct` 会命中 9.3 的类名断言。需要 HTTP 时请用 7.1。

### 7.8 浏览器 API 测试台

打开 <http://127.0.0.1:50000/api/tester> 即可在网页里验收全部接口，不需要另起进程，也不会再加载一份模型。WebUI 首页右上角也提供了「API 测试台 →」跳转按钮：

- **健康检查 / 音色列表**：页面加载时自动请求 `/api/health`、`/api/voices`，顶部概览同步刷新；
- **已保存音色合成**：选音色、改语速、切换 WAV/PCM 与流式后直接试听；
- **临时参考音频**：拖入或选择参考音频，支持 zero_shot / cross_lingual / instruct 三种模式；可一键载入 `asset/zero_shot_prompt.wav` 示例；
- **OpenAI 兼容**：调用 `/v1/audio/speech`，验证 SDK 请求格式；
- **流式播放**：`PCM + stream` 走 Web Audio，边收边播；页面同时显示 TTFB、总耗时、音频时长、采样率和响应头；
- **可观测性**：每次请求记录状态码/耗时/大小，点击日志行可回看响应的 JSON；各表单可一键复制等价 cURL。

测试台由 `api_routes.py` 直接托管 `local/api_tester.html`，示例音频来自 `/api/tester/sample.wav`。若把页面单独部署到其他域名，需自行处理 CORS；同源访问无此问题。

## 8. 运维

### 8.1 启动与停止

| 操作 | 方式 |
|---|---|
| 启动（前台） | 双击 `start-webui.bat`，Ctrl+C 停止 |
| 启动（后台） | `Start-Process ... -WindowStyle Hidden`（见 4.8 变体） |
| 查看端口 | `Get-NetTCPConnection -State Listen -LocalPort 50000` |
| 强制停止 | `Get-CimInstance Win32_Process -Filter "Name='python.exe'" \| Where CommandLine -match 'webui.py' \| Stop-Process -Force` |
| 改端口 | `start-webui.bat 50001` |

### 8.2 日志

`local\start-webui.ps1` 前台运行，日志直接打到控制台。需要留档时重定向：

```powershell
$ROOT = '<BASE>'
$REPO = "$ROOT\CosyVoice"
$py   = "$ROOT\tools\miniconda3\envs\cosyvoice\python.exe"

Start-Process $py `
  -ArgumentList "$REPO\webui.py", '--port', '50000', '--model_dir', "$ROOT\models\Fun-CosyVoice3-0.5B" `
  -WorkingDirectory $REPO -WindowStyle Hidden `
  -RedirectStandardOutput "$ROOT\webui.out.log" -RedirectStandardError "$ROOT\webui.err.log"
```

| 文件 | 内容 |
|---|---|
| `webui.err.log` | **主日志**：模型加载、各模式请求、RTF、traceback |
| `webui.out.log` | stdout（下载进度等） |

日志按关键字快速定位：

```powershell
Select-String -Path "$ROOT\webui.err.log" -Pattern 'Traceback|get .* inference request|yield speech len' | Select-Object -Last 20
```

> `pip` 安装日志与权重下载进度不由启动器产生；`download-model.ps1` 直接输出到控制台。

### 8.3 备份与迁移

| 内容 | 是否可重建 | 迁移建议 |
|---|---|---|
| `models\` | 可重下（5 GB） | **必带**，省一次下载 |
| `models\wetext\` | 可重下（约 13 MB） | 可带，或运行 `download-model.ps1` 重新下载 |
| `models\...\spk2info.pt` | 不可重建 | **必带**，自定义音色唯一副本 |
| `CosyVoice\` + 补丁 | 可从 Git 重建 | 必带 `webui-cosyvoice3.patch`、`frontend-wetext-local.patch` |
| `tools\miniconda3\envs\cosyvoice` | conda 环境**不保证跨机可用** | 目标机按第 4 章重建，勿直接拷贝 |
| `tools\ffmpeg\bin` | 可重下 | 可带 |
| `outputs\` | — | 按需 |

### 8.4 升级模型或代码

1. `git -C CosyVoice pull`；
2. **重新应用补丁**：`git apply local\patches\webui-cosyvoice3.patch`、`git apply local\patches\frontend-wetext-local.patch`（新版本可能有冲突，需手工合并）；
3. 若换模型版本，用 `local\start-webui.ps1 -ModelDir <新路径>` 或设置 `$env:COSYVOICE_MODEL`；
4. 清空 `outputs\` 后跑 5.2 冒烟测试。

### 8.5 显存监控

```powershell
nvidia-smi --query-gpu=utilization.gpu,memory.used,memory.total --format=csv -l 2
```

正常常驻约 3.3 GB。超过 7 GB 会开始 OOM，检查是否误开了 fp16 + vLLM（后者需 14 GB，本机禁用）。

本分支默认**不**自动换出显存；只有显式设置 `-OffloadIdle <秒>`（或 `COSYVOICE_OFFLOAD_IDLE`）为正数时，空闲达到该阈值才会把 PyTorch 已分配显存降到接近 0，整卡占用也会减少约 2.7 GB；详见下一节。

### 8.6 显存换出与游戏保护

`local/offload.py` 会把 `llm` / `flow` / `hift` 权重、前端 `spk2info` 里的张量，以及 speech tokenizer 的 onnxruntime CUDA 会话一起搬到 CPU；下一次合成请求到来时再自动搬回 GPU。

| 行为 | 默认 | 自定义 |
|---|---|---|
| 空闲自动换出 | 关闭（0） | 设为正数启用：`-OffloadIdle <秒>` 或 `COSYVOICE_OFFLOAD_IDLE` |
| 全屏游戏保护 | 开启 | `-AvoidGaming 0` 或 `COSYVOICE_AVOID_GAMING=0` 关闭 |
| 手动换出 | `POST /api/offload` 或 WebUI「释放显存」按钮 | 进行中的请求结束前会等待，忙时返回 409 |
| 手动加载 | 下一次合成自动加载，或 `POST /api/load` | 游戏保护生效时需 `?force=true` |

实测（RTX 5060 8GB，fp16）：模型常驻时整卡约 3.7 GB，换出后约 1.0 GB（其中约 0.8 GB 是系统/桌面基线），PyTorch 已分配显存从 1650 MB 降到约 16 MB。换出后仍会保留约 200 MB 的 CUDA 上下文/碎片，这是进程级开销；如要彻底归零需停止服务。

游戏保护检测的是 Windows 前台**全屏窗口**（覆盖整个显示器）且进程不在终端/浏览器/播放器/IDE 等排除列表中。窗口化或无边框窗口如果没有盖住整个显示器，不会触发；此时请用 WebUI 按钮或 API 手动换出。游戏结束后（前台不再是全屏游戏），下一次合成会自动加载，无需重启服务。

自检：

```powershell
# 以 -OffloadIdle 60 启动时，空闲 60s 后应看到 state=offloaded、loaded=false
Invoke-RestMethod http://127.0.0.1:50000/api/health | Select-Object -ExpandProperty offload

# 手动换出 / 加载
Invoke-RestMethod -Method Post http://127.0.0.1:50000/api/offload
Invoke-RestMethod -Method Post http://127.0.0.1:50000/api/load

# 端到端自检（换出 -> TTS 自动回载 -> 手动加载/换出）
<BASE>\tools\miniconda3\envs\cosyvoice\python.exe local\test-offload.py
```

---

## 9. 已知问题与排查

### 9.1 文本前端（wetext）资源

**已处理**：`local\download-model.ps1` 会把 `pengzhendong/wetext` 的中英文 tn 资源下载到 `<BASE>\models\wetext\`；`start-webui.ps1` 发现资源完整时设置 `COSYVOICE_WETEXT_DIR`，`cosyvoice/cli/frontend.py` 直接从本地 FST 文件初始化，启动过程不再访问 ModelScope。启动日志应出现：

```
INFO use wetext frontend (local: <BASE>\models\wetext)
```

本地资源目录至少需要 4 个文件：

```
models\wetext\
├─ zh\tn\tagger.fst
├─ zh\tn\verbalizer.fst
├─ en\tn\tagger.fst
└─ en\tn\verbalizer.fst
```

如果日志显示 `no frontend is avaliable`，或回退到 `use wetext frontend`（在线）：

1. 运行 `powershell -NoProfile -ExecutionPolicy Bypass -File local\download-model.ps1` 补齐资源；
2. 确认 `$env:COSYVOICE_WETEXT_DIR`（若设置）指向上述目录；
3. 资源缺失时会保持上游行为，从 ModelScope 在线拉取，可能被限流。临时规避可把数字/日期手写成汉字，或按上面 4 个文件手动补齐。

### 9.2 流式输出一卡一卡

**原因（两层）**：

1. **模型层**：分块长度在 1.36 / 2 / 4 / 4 / 3.4 秒之间跳变（`token_hop_len` 从 2 秒逐步放大到 4 秒），首块需 2.69–3.4 秒，整体 RTF 0.93，缓冲余量常常被吃穿。实测第 1 块 2 秒音频播完时，第 2 块还没算出来，中间空 1.44 秒。
2. **界面层**：Gradio 流式播放需要 ffmpeg 转 HLS 分片；缺 ffmpeg 会退化成"整段替换播放器"，进度跳回开头。

**缓解**：

| 方案 | 效果 | 代价 |
|---|---|---|
| 关闭「是否流式推理」 | 最稳，无断点 | 首句等 3–5 秒 |
| 句子级流水线（逐句合成、排队播放） | 最稳，推荐长文本 | 需改代码 |
| 调大 `stream_scale_factor`（`cli/model.py`） | 块更长、开销摊薄 | 首句更晚 |
| 装 ffmpeg（已完成） | 修掉"跳回开头" | 修不了算力不足 |

### 9.3 页面一直转圈、不报错

**原因**：`prompt_text` 缺 `<|endofprompt|>`。LLM 线程断言失败后静默退出，主线程无限等待。

**判断**：`nvidia-smi` 显示 GPU 占用 ~1%，日志里有 `AssertionError: <|endofprompt|> not detected`。

**处理**：补前缀。WebUI 已自动补，Python API 需自己保证。

### 9.4 下载极慢

**原因**：系统代理 127.0.0.1:7897 被 pip/requests 自动继承，代理节点对国内镜像限速至 350 KB/s。

**处理**：脚本内加 `$env:NO_PROXY='*'`；pip 指定清华源；模型走 ModelScope 直连。仅在下载 GitHub Release（如 ffmpeg）时才走代理。

### 9.5 生成音频报 `FileNotFoundError`

**原因**：缺 ffmpeg **或 ffprobe**。Gradio 调 pydub → ffprobe。

**处理**：确认 `<BASE>\tools\ffmpeg\bin\ffprobe.exe` 存在；`local\start-webui.ps1` 会自动把它加入 PATH；用 `where.exe ffprobe` 验证。

### 9.6 下拉框音色数量不对 / 提示"已存在"

**原因**：Gradio 下拉选项是**服务启动时的快照**，不会自动感知 `spk2info.pt` 变化。

**处理**：本部署已修（`demo.load` 自动刷新 + 「刷新音色列表」按钮 + `allow_custom_value=True`）。若仍不正常，重启服务。

### 9.7 禁止运行脚本

```
无法加载文件 local\start-webui.ps1，因为在此系统上禁止运行脚本
```

**处理**：用 `start-webui.bat`（内部已带 `-ExecutionPolicy Bypass`），或
`powershell -ExecutionPolicy Bypass -File .\local\start-webui.ps1`。

### 9.8 显存不足 / CUDA OOM

- 关闭 `load_vllm`（本机禁开，需 14 GB）；
- 默认已用 fp16 权重（1.71 GB），切回 fp32 会涨到 3.33 GB，见 5.5；
- 缩短单段文本、关闭流式；
- 确认没有其他进程占用显存：`nvidia-smi --query-compute-apps=pid,used_memory --format=csv`。

### 9.9 合成文本过短告警

```
WARNING synthesis text ... too short than prompt text ..., this may lead to bad performance
```

合成文本比参考文本还短时出现，音质可能下降。属正常提示，不影响使用。

---

### 9.10 speech_tokenizer 未使用 GPU

**现象**：启动日志出现

```
Specified provider 'CUDAExecutionProvider' is not in available provider names.
Available providers: 'AzureExecutionProvider, CPUExecutionProvider'
```

**原因**：装了 CPU 版 `onnxruntime`。`speech_tokenizer_v3.onnx`（0.9 GB）是流程里最重的 CPU 环节。

**处理**：换 `onnxruntime-gpu`（见 4.4 附注），并保证导入顺序（见 9.11）。实测 0.40 s → 0.03 s。
注意 `campplus.onnx` 保持 CPU 即可——它只有 27 MB、单次 13 ms，放到 GPU 反而因 kernel 启动开销略慢（实测 13.6 ms → 15.6 ms）。

### 9.11 `ImportError: DLL load failed ... 初始化例程失败`

**现象**：装了 onnxruntime-gpu 后启动即崩，报 `onnxruntime_pybind11_state` 加载失败。

**原因**：**gradio 先于 onnxruntime 导入**。实测导入顺序决定成败：

| 顺序 | 结果 |
|---|---|
| `torch → onnxruntime → gradio` | ✅ |
| `gradio → torch → onnxruntime` | ❌ |
| `gradio → onnxruntime` | ❌ |

**处理**：`webui.py` 顶部已固定为 `torch → onnxruntime → gradio`。自己写脚本时也要遵守，或在 `import gradio` 之前先 `import onnxruntime`。另外需把 `torch/lib` 加入 DLL 搜索路径（`os.add_dll_directory`），否则 GPU provider 找不到 cuDNN。

## 10. 补丁清单（webui.py / frontend.py）

本地对官方 `webui.py` 的全部改动在 `local\patches\webui-cosyvoice3.patch`；`cosyvoice\cli\frontend.py` 仅新增本地 wetext 资源解析，改动在 `local\patches\frontend-wetext-local.patch`。

### 10.1 修复自然语言控制（必须）

官方调用 `inference_instruct(tts_text, sft_dropdown, ...)`，该接口首行即
`assert self.__class__.__name__ == 'CosyVoice'`，在 CosyVoice3 上**必然报错**。
改为 `inference_instruct2(tts_text, instruct_text, prompt_wav, ...)`，并补充：

- 该模式必须有 prompt 音频（本模型无预置音色）；
- instruct 自动补 `You are a helpful assistant. ...<|endofprompt|>`；
- prompt_text 在该模式不参与，给出提示。

### 10.2 prompt 文本自动补前缀

`3s 极速复刻` 模式下，若逐字稿缺 `<|endofprompt|>`，自动补
`You are a helpful assistant.<|endofprompt|>`，避免 9.3 的静默挂起。

### 10.3 音色保存与复用

新增 `save_speaker()` / `refresh_spk_choices()` / `is_saved_zero_shot()`：

- 「保存当前音色」按钮 → `add_zero_shot_spk()` + `save_spkinfo()`；
- 「预训练音色」分支先判断是否为已保存的复刻音色，是则走
  `inference_zero_shot(..., zero_shot_spk_id=...)`，否则走 `inference_sft()`；
- `demo.load` + 刷新按钮解决下拉快照问题；
- `allow_custom_value=True`，否则 Gradio 校验报 `Value: xxx is not in the list of choices`。

### 10.4 流式播放组件

`gr.Audio(streaming=True)` 恢复（需 ffmpeg + ffprobe）。若环境无 ffmpeg，改回 `gr.Audio(label="合成音频", autoplay=True)` 即可退化为非流式。

### 10.5 界面文案

四个文本框标签改为自解释（合成文本 / prompt 逐字稿 / instruct 指令 / 音色名称），避免与旧版 CosyVoice 的语义混淆。

---

## 11. 安全与合规

- **模型许可**：代码 Apache-2.0；权重为 bilibili/通义 Model Use License，**可商用但有限制条款**，商用前须逐条核对原文。
- **声音权**：克隆他人声音须取得明确授权。国内《民法典》第 1023 条保护自然人声音权益，参照肖像权处理。
- **生成内容标识**：按《互联网信息服务深度合成管理规定》，对外发布的合成语音应显著标识，不得用于伪造他人言论。
- **数据边界**：全部推理在本地完成，音频不出本机；文本前端 FST 资源也改为本地 `models\wetext` 加载，运行期不再访问 ModelScope（仅首次运行 `download-model.ps1` 下载资源时联网）。
- **服务暴露**：WebUI 默认监听 `0.0.0.0`（官方代码如此）。若不需要局域网访问，建议改为 `127.0.0.1`，避免无鉴权接口被内网滥用。

---

## 附录 A：关键文件清单

| 路径 | 说明 |
|---|---|
| `local\start-webui.bat` / `.ps1` | 启动器，处理编码/PATH/ffmpeg |
| `local\test-tts.py` | 冒烟测试 + Python 示例 |
| `local\requirements-win.txt` | 改造后依赖清单（35 项） |
| `local\download-model.ps1` | 增量下载权重与 wetext 本地资源，逐文件校验 |
| `local\add-defender-exclusions.ps1` | 添加 Windows Defender 排除（需管理员） |
| `local\patches\webui-cosyvoice3.patch` | webui.py 全部补丁 |
| `local\patches\frontend-wetext-local.patch` | frontend.py 本地 wetext 补丁 |
| `local\test-webui-http.py` | Gradio HTTP API 端到端测试 |
| `local\test-save-spk.py` | 音色保存/复用测试 |
| `local\test-instruct.py` | 三种 instruct 指令验证 |
| `local\bench.py` / `bench-stream.py` | 性能与流式节奏基准 |

## 附录 B：版本锁定

```
python          3.10.22
torch           2.8.0+cu128        torchaudio 2.8.0+cu128
numpy           1.26.4             onnxruntime-gpu 1.22.0
transformers    4.51.3             tokenizers 0.21.4
gradio          5.4.0              gradio-client 1.4.2
modelscope      1.20.0             huggingface-hub 0.36.2
wetext          0.0.4              kaldifst 1.9.2
soundfile       0.12.1             librosa 0.10.2
openai-whisper  20231117           tiktoken 0.14.0
fastapi         0.115.6            uvicorn 0.30.0
pydantic        2.7.0              diffusers 0.29.0
setuptools      80.10.2            (须 <81，否则 pkg_resources 缺失)
ffmpeg          N-129746-g840e827cc0-20261209（含 ffprobe）
```

## 附录 C：常用命令速查

```powershell
$ROOT = '<BASE>'
$REPO = "$ROOT\CosyVoice"
$py   = "$ROOT\tools\miniconda3\envs\cosyvoice\python.exe"

# 前台启动
& "$REPO\local\start-webui.bat"

# 后台启动并记录日志
Start-Process $py `
  -ArgumentList "$REPO\webui.py", '--port', '50000', '--model_dir', "$ROOT\models\Fun-CosyVoice3-0.5B" `
  -WorkingDirectory $REPO -WindowStyle Hidden `
  -RedirectStandardOutput "$ROOT\webui.out.log" -RedirectStandardError "$ROOT\webui.err.log"

# 冒烟测试
$env:PYTHONUTF8='1'; & $py "$REPO\local\test-tts.py"

# 流式节奏基准
& $py "$REPO\local\bench-stream.py"

# 显存/负载
nvidia-smi --query-gpu=utilization.gpu,memory.used,memory.total --format=csv -l 1

# 服务是否在跑
Get-NetTCPConnection -State Listen -LocalPort 50000

# 停止服务
Get-CimInstance Win32_Process -Filter "Name='python.exe'" |
  Where-Object { $_.CommandLine -match 'webui.py' } | Stop-Process -Force

# 看最近错误
Select-String -Path "$ROOT\webui.err.log" -Pattern 'Traceback' | Select-Object -Last 3

# 装新包（务必绕代理，否则被限速到 350 KB/s）
$env:NO_PROXY='*'
& $py -m pip install -i https://pypi.tuna.tsinghua.edu.cn/simple/ <包名>
```
