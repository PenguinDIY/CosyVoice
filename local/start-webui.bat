@echo off
rem Fun-CosyVoice3 local WebUI launcher (penguindiy/local branch)
rem Usage: start-webui.bat [port]
setlocal
set "HERE=%~dp0"

where pwsh >nul 2>nul
if %ERRORLEVEL%==0 (
  pwsh -NoLogo -ExecutionPolicy Bypass -File "%HERE%start-webui.ps1" %*
) else (
  powershell -NoLogo -ExecutionPolicy Bypass -File "%HERE%start-webui.ps1" %*
)

if errorlevel 1 pause
endlocal
