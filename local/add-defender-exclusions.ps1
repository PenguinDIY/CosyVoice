<#
.SYNOPSIS
    为 CosyVoice 启动添加 Windows Defender 排除目录。

.DESCRIPTION
    添加 conda 环境、Fun-CosyVoice3 模型目录、torch 目录和本地 wetext 资源目录的
    扫描排除，减少首次导入 PyTorch / 加载权重时的杀毒扫描开销。
    需要管理员权限；普通权限运行时会自动请求 UAC 提升。

.EXAMPLE
    powershell -NoProfile -ExecutionPolicy Bypass -File .\add-defender-exclusions.ps1
#>
$ErrorActionPreference = 'Stop'

$identity  = [Security.Principal.WindowsIdentity]::GetCurrent()
$principal = New-Object Security.Principal.WindowsPrincipal($identity)
if (-not $principal.IsInRole([Security.Principal.WindowsBuiltInRole]::Administrator)) {
    Write-Host '需要管理员权限，正在请求 UAC 提升...' -ForegroundColor Yellow
    $arguments = @('-NoProfile', '-ExecutionPolicy', 'Bypass', '-File', $PSCommandPath)
    try {
        Start-Process -FilePath 'powershell.exe' -Verb RunAs -ArgumentList $arguments -Wait
    } catch {
        Write-Host "提升失败：$($_.Exception.Message)" -ForegroundColor Red
        exit 1
    }
    exit $LASTEXITCODE
}

$RepoRoot = Split-Path -Parent $PSScriptRoot
$Base     = Split-Path -Parent $RepoRoot

$paths = @(
    (Join-Path $Base 'tools\miniconda3\envs\cosyvoice'),
    (Join-Path $Base 'models\Fun-CosyVoice3-0.5B'),
    (Join-Path $Base 'tools\miniconda3\envs\cosyvoice\Lib\site-packages\torch'),
    (Join-Path $Base 'models\wetext')
)

$failed = $false
foreach ($path in $paths) {
    if (-not (Test-Path $path)) {
        Write-Host "[skip] $path（目录不存在）" -ForegroundColor Yellow
        continue
    }
    try {
        Add-MpPreference -ExclusionPath $path -ErrorAction Stop
        Write-Host "[add ] $path"
    } catch {
        Write-Host "[fail] $path：$($_.Exception.Message)" -ForegroundColor Red
        $failed = $true
    }
}

Write-Host ''
Write-Host '当前 ExclusionPath：'
Get-MpPreference | Select-Object -ExpandProperty ExclusionPath | ForEach-Object { Write-Host "  $_" }
if ($failed) { exit 1 }
