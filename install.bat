@echo off
cd /d "%~dp0"
py -3.12 -m venv .venv || py -3.11 -m venv .venv || py -3.10 -m venv .venv
if not errorlevel 1 ".venv\Scripts\python.exe" -m pip install -r requirements.txt
pause
