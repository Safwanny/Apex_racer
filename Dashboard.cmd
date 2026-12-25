@echo off
cd /d "%~dp0"
if not exist ".runtime\venv\Scripts\pythonw.exe" (
  echo Run setup.ps1 once to create the local uv environment.
  pause
  exit /b 1
)
start "" ".runtime\venv\Scripts\pythonw.exe" -m apex.dashboard
if errorlevel 1 pause
