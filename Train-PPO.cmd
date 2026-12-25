@echo off
setlocal
cd /d "%~dp0"
title PPO-09 training
if not exist ".runtime\venv\Scripts\python.exe" (
  echo ERROR - Run setup.ps1 first to create the local environment.
  pause
  exit /b 1
)
".runtime\venv\Scripts\python.exe" -u -m apex.unattended %* --stage ppo
set "status=%errorlevel%"
echo.
if "%status%"=="0" (echo PPO-09 command completed successfully.) else (echo PPO-09 ERROR - exit code %status%. See details above.)
echo Press a key to dismiss this window.
pause >nul
exit /b %status%
