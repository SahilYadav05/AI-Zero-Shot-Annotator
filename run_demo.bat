@echo off
rem Double-click to start the live demo website. It opens http://127.0.0.1:8000 in your browser.
rem Keep this window open during the demo; close it (or press Ctrl+C) to stop the server.
cd /d "%~dp0"
start "" cmd /c "timeout /t 6 >nul & start http://127.0.0.1:8000"
if exist ".venv\Scripts\python.exe" (".venv\Scripts\python.exe" web\server.py %*) else (python web\server.py %*)
pause
