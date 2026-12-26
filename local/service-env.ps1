# 供同目录三个启动入口点调用，使用调用方的 $ModelDir。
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
