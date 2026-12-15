@echo off
setlocal
cd /d "%~dp0"
set "PYTHONDONTWRITEBYTECODE=1"
set "PROJECT_PYTHON=.venv\Scripts\python.exe"
if exist "%PROJECT_PYTHON%" goto check
python -c "import sys; sys.exit(sys.version_info < (3, 11))"
if errorlevel 1 goto failed
python -m venv .venv
if errorlevel 1 goto failed
:check
"%PROJECT_PYTHON%" -c "import sys; sys.exit(sys.version_info < (3, 11))"
if errorlevel 1 goto failed
"%PROJECT_PYTHON%" -c "from importlib.metadata import version; import dotenv, flask, deepagents, langchain_openai; raise SystemExit(version('deepagents') != '0.7.44')" >nul 2>&1
if not errorlevel 1 goto launch
"%PROJECT_PYTHON%" -m pip install -r requirements.txt
if errorlevel 1 goto failed
:launch
echo Open http://127.0.0.1:8765 in your browser after the app starts.
"%PROJECT_PYTHON%" app.py
if errorlevel 1 goto failed
exit /b 0
:failed
echo Could not start the app. See the error above and the README.
pause
exit /b 1
