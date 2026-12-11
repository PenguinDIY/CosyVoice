<#
.SYNOPSIS
    下载 Fun-CosyVoice3-0.5B-2512 推理所需权重（约 5.05 GB）。

.DESCRIPTION
    官方仓库全量权重 9.08 GB，本脚本只取推理必需的 13 个文件，跳过：
      - llm.rl.pt                        (1.93 GB, RL 版权重，与 llm.pt 二选一)
      - flow.decoder.estimator.fp32.onnx (1.27 GB, TensorRT 用)
      - speech_tokenizer_v3.batch.onnx   (0.92 GB, 批量推理用)
    逐文件校验字节数，任一不符即失败。

.PARAMETER TargetDir
    保存目录。默认 $env:COSYVOICE_MODEL，再退回 <BASE>\models\Fun-CosyVoice3-0.5B。

.EXAMPLE
    powershell -NoProfile -ExecutionPolicy Bypass -File .\download-model.ps1
#>
param(
    [string]$TargetDir = ''
)

$ErrorActionPreference = 'Stop'

$RepoRoot = Split-Path -Parent $PSScriptRoot
$Base     = Split-Path -Parent $RepoRoot

if (-not $TargetDir) { $TargetDir = $env:COSYVOICE_MODEL }
if (-not $TargetDir) { $TargetDir = Join-Path $Base 'models\Fun-CosyVoice3-0.5B' }

$Repo   = 'FunAudioLLM/Fun-CosyVoice3-0.5B-2512'
$Base_  = "https://www.modelscope.cn/models/$Repo/resolve/master/"
$ApiUrl = "https://www.modelscope.cn/api/v1/models/$Repo/repo/files?Revision=master&Recursive=True"

New-Item -ItemType Directory -Force -Path $TargetDir | Out-Null

$want = @(
    'llm.pt',
    'flow.pt',
    'hift.pt',
    'campplus.onnx',
    'speech_tokenizer_v3.onnx',
    'cosyvoice3.yaml',
    'configuration.json',
    'CosyVoice-BlankEN/config.json',
    'CosyVoice-BlankEN/generation_config.json',
    'CosyVoice-BlankEN/merges.txt',
    'CosyVoice-BlankEN/model.safetensors',
    'CosyVoice-BlankEN/tokenizer_config.json',
    'CosyVoice-BlankEN/vocab.json'
)

Write-Host "目标目录: $TargetDir"
$meta = (Invoke-RestMethod $ApiUrl -TimeoutSec 60 -Headers @{'User-Agent' = 'Mozilla/5.0'}).Data.Files |
        Where-Object { $_.Type -eq 'blob' } |
        Group-Object Path -AsHashTable -AsString

$total = 0
foreach ($rel in $want) {
    $size = [int64]$meta[$rel].Size
    $dst  = Join-Path $TargetDir ($rel -replace '/', '\')
    New-Item -ItemType Directory -Force -Path (Split-Path $dst) | Out-Null

    if ((Test-Path $dst) -and ((Get-Item $dst).Length -eq $size)) {
        Write-Host ("[skip] {0,-40} {1,8:N1} MB" -f $rel, ($size / 1MB))
    } else {
        Write-Host ("[get ] {0,-40} {1,8:N1} MB" -f $rel, ($size / 1MB))
        & curl.exe -L -C - --retry 5 --retry-delay 3 --max-time 1800 -o $dst ($Base_ + $rel)
        if ($LASTEXITCODE -ne 0) { throw "curl 失败: $rel (exit $LASTEXITCODE)" }
        $got = (Get-Item $dst).Length
        if ($got -ne $size) { throw "大小不符: $rel 期望 $size 实际 $got" }
    }
    $total += $size
}

Write-Host ("`n完成，共 {0:N2} GB -> {1}" -f ($total / 1GB), $TargetDir)
Write-Host '提示：若下载缓慢，确认已设置 $env:NO_PROXY=''*''（系统代理会限速国内镜像）。'
