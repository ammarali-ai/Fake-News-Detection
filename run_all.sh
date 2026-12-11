#!/bin/bash
# Reproduce every result in the reports. SVM part ~30 min on a laptop; BERT part several hours on a CPU.
# Usage: ./run_all.sh            (everything)
#        ./run_all.sh --no-bert  (skip the slow BERT runs)
set -e -o pipefail
cd "$(dirname "$0")"
mkdir -p results
if [ ! -d .venv ]; then python3 -m venv .venv; fi
source .venv/bin/activate
pip install -q -r requirements-bert.txt
{
python scripts/download_data.py
python -m pytest -q
cd src
python train_svm.py
python improve.py
python analysis.py
python thesis_extra.py
python demo_examples.py
if [ "$1" != "--no-bert" ]; then
  python train_bert.py --lang ur
  python train_bert.py --lang es
  python train_bert.py --lang en
fi
python intervals.py
python make_figures.py
python record_environment.py
} 2>&1 | tee results/run_all.log
