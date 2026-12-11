@echo off
REM Called by run_all.bat; runs every step. Argument: --no-bert to skip BERT.
cd /d "%~dp0\.."
python scripts\download_data.py || exit /b 1
python -m pytest -q || exit /b 1
cd src
python train_svm.py || exit /b 1
python improve.py || exit /b 1
python analysis.py || exit /b 1
python thesis_extra.py || exit /b 1
python demo_examples.py || exit /b 1
if not "%1"=="--no-bert" (
  python train_bert.py --lang ur || exit /b 1
  python train_bert.py --lang es || exit /b 1
  python train_bert.py --lang en || exit /b 1
)
python intervals.py || exit /b 1
python make_figures.py || exit /b 1
python record_environment.py || exit /b 1
