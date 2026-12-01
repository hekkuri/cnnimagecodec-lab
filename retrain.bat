@echo off
setlocal
cd /d "%~dp0" || goto :failed
call install.bat || goto :failed
".venv\Scripts\python.exe" train.py --bits 1 2 3 4 --epochs 20 --batch-size 24 || goto :failed
".venv\Scripts\python.exe" test.py || goto :failed
echo Models saved in models\improved\ and results in results\.
pause
exit /b 0
:failed
echo The run stopped after an error. See the message above.
pause
exit /b 1
