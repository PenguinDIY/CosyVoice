param(
    [ValidateRange(1,65535)][int]$Port = 50000,
    [string]$ModelDir = '',
    [ValidateSet('fp16','fp32')][string]$Dtype = 'fp16',
    [double]$OffloadIdle = 0,
    [ValidateSet(0,1)][int]$AvoidGaming = 1,
    [string]$VoiceFile = ''
)
. (Join-Path $PSScriptRoot 'service-env.ps1')
$runtimeArgs = @('--port', $Port, '--model-dir', $ModelDir, '--dtype', $Dtype,
                 '--offload-idle', $OffloadIdle, '--avoid-gaming', $AvoidGaming)
if ($VoiceFile) { $runtimeArgs += @('--voice-file', $VoiceFile) }
Write-Host "CosyVoice Runtime: http://127.0.0.1:$Port"
Set-Location $RepoRoot
& $Py (Join-Path $RepoRoot 'local\runtime.py') @runtimeArgs
exit $LASTEXITCODE
