@echo off
setlocal
cd /d "%~dp0" || exit /b 1
if exist ".venv\Scripts\python.exe" goto :install
set "PYTHON_MANAGER_AUTOMATIC_INSTALL=false"
py -3.10 -m venv .venv || py -3.11 -m venv .venv || py -3.12 -m venv .venv || goto :python
goto :install
:python
python -c "import sys; sys.exit(sys.version_info[:2] not in [(3,10),(3,11),(3,12)])" >nul 2>&1 || goto :failed
python -m venv .venv || goto :failed
:install
".venv\Scripts\python.exe" -m pip install -r requirements.txt
exit /b %errorlevel%
:failed
echo Install Python 3.10-3.12 x64 with the py launcher or add Python to PATH.
exit /b 1
