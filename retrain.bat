@echo off
cd /d "%~dp0"
".venv\Scripts\python.exe" train.py --bits 1 2 3 4 --epochs 20 --batch-size 24 && ".venv\Scripts\python.exe" test.py
pause
