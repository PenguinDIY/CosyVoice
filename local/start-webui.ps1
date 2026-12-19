<#
.SYNOPSIS
    Fun-CosyVoice3 本地 WebUI 启动器（penguindiy/local 分支）

.DESCRIPTION
    自动定位仓库、Python 环境、模型目录与 ffmpeg。
    默认假设如下布局，任一环节可用参数或环境变量覆盖：

        <BASE>\
        ├─ CosyVoice\          <- 本仓库（local\ 的上一级）
        ├─ models\Fun-CosyVoice3-0.5B\
        ├─ models\wetext\      <- 文本前端资源（可选；缺失时回退 ModelScope 在线加载）
        └─ tools\
           ├─ miniconda3\envs\cosyvoice\python.exe
           └─ ffmpeg\bin\

.PARAMETER Port
    监听端口，默认 50000。

.PARAMETER ModelDir
    模型目录。默认取 $env:COSYVOICE_MODEL，再退回 <BASE>\models\Fun-CosyVoice3-0.5B。

.PARAMETER Dtype
    fp16（默认，权重转半精度，显存约减半）或 fp32（原始精度）。

.PARAMETER OffloadIdle
    空闲多少秒后把模型从显存换出到内存。默认 0（不自动换出）；设为正数即启用。
    换出后下一次合成会自动加载，游戏结束后也会自动恢复。

.PARAMETER AvoidGaming
    检测到全屏游戏时立即换出并拒绝加载，默认 1（开启）；设为 0 关闭游戏保护。

.EXAMPLE
    .\start-webui.ps1 -Port 50001
    .\start-webui.ps1 -ModelDir D:\models\Fun-CosyVoice3-0.5B
    .\start-webui.ps1 -Dtype fp32
    .\start-webui.ps1 -OffloadIdle 300 -AvoidGaming 1
#>
param(
    [int]$Port = 50000,
    [string]$ModelDir = '',
    [ValidateSet('fp16', 'fp32')]
    [string]$Dtype = 'fp16',
    [double]$OffloadIdle = 0,
    [ValidateSet(0, 1)]
    [int]$AvoidGaming = 1
)

$ErrorActionPreference = 'Stop'

$RepoRoot = Split-Path -Parent $PSScriptRoot          # ...\CosyVoice
$Base     = Split-Path -Parent $RepoRoot              # ...\（部署根目录）

# ---- Python ----
$Py = $env:COSYVOICE_PY
if (-not $Py) {
    foreach ($c in @(
        (Join-Path $Base 'tools\miniconda3\envs\cosyvoice\python.exe'),
        (Join-Path $RepoRoot 'tools\miniconda3\envs\cosyvoice\python.exe')
    )) {
        if (Test-Path $c) { $Py = $c; break }
    }
}
if (-not $Py) {
    $cmd = Get-Command python -ErrorAction SilentlyContinue
    if ($cmd) { $Py = $cmd.Source }
}
if (-not $Py -or -not (Test-Path $Py)) {
    throw "找不到 python.exe。请设置环境变量 COSYVOICE_PY，或按 DEPLOY.md 第 4 章创建 conda 环境。"
}

# ---- 模型 ----
if (-not $ModelDir) { $ModelDir = $env:COSYVOICE_MODEL }
if (-not $ModelDir) { $ModelDir = Join-Path $Base 'models\Fun-CosyVoice3-0.5B' }
if (-not (Test-Path $ModelDir)) {
    throw "找不到模型目录：$ModelDir`n请先运行 local\download-model.ps1，或用 -ModelDir 指定。"
}

# ---- ffmpeg（流式播放需要 ffmpeg + ffprobe）----
$FFmpegBin = $env:COSYVOICE_FFMPEG
if (-not $FFmpegBin) {
    $cand = Join-Path $Base 'tools\ffmpeg\bin'
    if (Test-Path $cand) { $FFmpegBin = $cand }
}
if ($FFmpegBin -and (Test-Path $FFmpegBin)) {
    $env:Path = "$FFmpegBin;$env:Path"
} else {
    Write-Host 'warn: 未找到 ffmpeg（流式播放会失败，非流式不受影响）' -ForegroundColor Yellow
}

# ---- wetext 文本前端资源（本地目录，避免每次启动访问 ModelScope）----
$WetextDir = $env:COSYVOICE_WETEXT_DIR
if (-not $WetextDir) { $WetextDir = Join-Path $Base 'models\wetext' }
$WetextReady = (Test-Path (Join-Path $WetextDir 'zh\tn\tagger.fst')) -and
               (Test-Path (Join-Path $WetextDir 'zh\tn\verbalizer.fst')) -and
               (Test-Path (Join-Path $WetextDir 'en\tn\tagger.fst')) -and
               (Test-Path (Join-Path $WetextDir 'en\tn\verbalizer.fst'))
if ($WetextReady) {
    $env:COSYVOICE_WETEXT_DIR = $WetextDir
} else {
    Write-Host "warn: 本地 wetext 资源不完整（$WetextDir），将回退到 ModelScope 在线加载；可运行 local\download-model.ps1 补齐" -ForegroundColor Yellow
    $WetextDir = $null
}

$env:PYTHONIOENCODING         = 'utf-8'
$env:PYTHONUTF8               = '1'
$env:GRADIO_ANALYTICS_ENABLED = 'False'

Write-Host "python : $Py"
Write-Host "repo   : $RepoRoot"
Write-Host "model  : $ModelDir"
Write-Host "wetext : $(if ($WetextReady) { $WetextDir } else { '(未找到，回退在线加载)' })"
Write-Host "ffmpeg : $(if ($FFmpegBin) { $FFmpegBin } else { '(未找到)' })"
Write-Host "dtype  : $Dtype"
Write-Host "offload: $(if ($OffloadIdle -gt 0) { "空闲 ${OffloadIdle}s 后换出" } else { '空闲自动换出已关闭' })；游戏保护=$(if ($AvoidGaming -eq 1) { '开启' } else { '关闭' })"
Write-Host "url    : http://127.0.0.1:$Port"
Write-Host "stop   : Ctrl+C"
Write-Host ''

Set-Location $RepoRoot
& $Py (Join-Path $RepoRoot 'webui.py') --port $Port --model_dir $ModelDir --dtype $Dtype --offload-idle $OffloadIdle --avoid-gaming $AvoidGaming
