@echo off
rem Double-click to start the web app, then open http://127.0.0.1:7860
cd /d "%~dp0"
if exist ".venv\Scripts\python.exe" (".venv\Scripts\python.exe" app.py %*) else (python app.py %*)
pause
