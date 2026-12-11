@echo off
REM Reproduce every result in the reports. Add --no-bert to skip the slow BERT runs.
REM Output is shown on screen and saved to results\run_all.log
cd /d "%~dp0"
if not exist results mkdir results
if not exist .venv ( py -m venv .venv || python -m venv .venv )
call .venv\Scripts\activate.bat
pip install -r requirements-bert.txt
powershell -NoProfile -ExecutionPolicy Bypass -Command "cmd /c scripts\run_steps.bat %1 2>&1 | Tee-Object -FilePath results\run_all.log"
pause
