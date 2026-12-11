# How the results in this folder were produced

All results were produced on 11 December 2026 on a cloud machine (4-core CPU, 16 GB RAM, no GPU),
seed 42, package versions in `environment.json`. Each step was run separately and wrote its own log:

| Step | Command (from `src/`) | Log | Results file |
|---|---|---|---|
| SVM experiments | `python train_svm.py` | `svm.log` | `svm_en.json`, `svm_ur.json`, `svm_es.json` |
| Multilingual BERT, Urdu | `python train_bert.py --lang ur` | `bert_ur.log` | `bert_ur.json` |
| E5 embeddings and ensembles | `python improve.py` | `improve.log` | `improve_ur.json`, `improve_es.json` |
| Multilingual BERT, Spanish | `python train_bert.py --lang es` (folds 1-4 in `bert_es_folds1-4.log`, run resumed for fold 5) | `bert_es.log` | `bert_es.json` |
| Baselines and checks | `python analysis.py` | `analysis.log` | `analysis.json` |
| Thesis statistics | `python thesis_extra.py` | `thesis_extra.log` | `thesis_extra.json` |
| English BERT | `python train_bert.py --lang en --resume` (restarted from checkpoints after machine restarts) | `bert_en.log` | `bert_en.json` |
| Demo examples | `python demo_examples.py` | - | `demo_examples.json` |
| 95% intervals | `python intervals.py` | - | `intervals.json` |
| Figures, environment | `python make_figures.py`, `python record_environment.py` | - | `figures/`, `environment.json` |
| Automatic tests | `python -m pytest -q` (from the project folder) | `pytest.log` | 7 passed |

Spanish BETO (`--lang es_beto`) was prepared but not run. `run_all.bat` / `run_all.sh` run all of the
steps above in one go and save a single `run_all.log`.
