param(
    [ValidateRange(1,65535)][int]$Port = 50060,
    [string]$ModelDir = '',
    [string]$RuntimeUrl = 'http://127.0.0.1:50000',
    [ValidateRange(0,86400)][int]$IdleSeconds = 600
)
. (Join-Path $PSScriptRoot 'service-env.ps1')
Write-Host "CosyVoice Studio: http://127.0.0.1:$Port -> $RuntimeUrl"
Set-Location $RepoRoot
& $Py (Join-Path $RepoRoot 'local\studio.py') --port $Port --model-dir $ModelDir --runtime-url $RuntimeUrl --idle-seconds $IdleSeconds
exit $LASTEXITCODE
