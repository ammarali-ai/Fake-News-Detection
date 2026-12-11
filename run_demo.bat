@echo off
REM Fake News Detector - one-click start for Windows
cd /d "%~dp0"
if not exist .venv (
  echo First run: creating a Python environment and installing packages. This takes a few minutes...
  py -m venv .venv || python -m venv .venv
  call .venv\Scripts\activate.bat
  python -m pip install --upgrade pip
  pip install -r requirements.txt
) else (
  call .venv\Scripts\activate.bat
)
echo Starting the demo. Your browser will open at http://127.0.0.1:7860
python app.py
pause
