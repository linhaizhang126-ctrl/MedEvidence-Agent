@echo off
setlocal
cd /d "%~dp0"
call ensure-env.cmd || exit /b 1
set "PYTHONUTF8=1"
echo Open http://127.0.0.1:8765
".venv\Scripts\python.exe" app.py
if errorlevel 1 pause
