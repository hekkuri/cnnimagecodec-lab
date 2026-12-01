@echo off
setlocal
cd /d "%~dp0" || goto :failed
call install.bat || goto :failed
".venv\Scripts\python.exe" test.py || goto :failed
echo Results saved in results\.
pause
exit /b 0
:failed
echo The run stopped after an error. See the message above.
pause
exit /b 1
