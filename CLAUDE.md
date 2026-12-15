# CLAUDE.md

Notes for Claude Code (or any AI coding assistant) working in this repository.

## What this project is

A research-style comparison of fake news classifiers for **English, Urdu and Spanish**:
TF-IDF + linear SVM, fine-tuned BERT models, and ensembles with multilingual E5 sentence
embeddings. The web demo (`app.py`) uses the small calibrated SVM models in `models/`.

Author: Muhammad Ammar Ali. Rebuilt in December 2026 with AI assistance (see the README).

## Ground rules

- **Every number must come from a file in `results/`.** Never type a result into the README or the
  reports by hand, and never round in a way that changes the meaning. If code changes, re-run it and
  read the new value from the JSON.
- **Never tune on the test set.** Choices (features, C, ensemble members, thresholds) are made with
  training or validation data only. Urdu uses grouped cross-validation because many fake articles
  are rewrites of real ones. The Urdu test set was seen once before grouped CV was adopted; that
  fact must stay in the README and reports.
- **WELFake labels are inverted** compared with the Zenodo page. This project uses 1 = fake. Do not
  "fix" this in `src/data.py`.
- **English accuracy mainly reflects outlet style**, not fact checking. Keep that caveat wherever the
  English number appears.
- **Do not bring back the old "90% accuracy" CV figure.** It could not be reproduced.
- Keep the "Use of AI tools" section and the academic-integrity line in the README and every report.
  Polishing must never soften limitations.

## Layout

| Path | What it holds |
|---|---|
| `src/data.py` | Loading and cleaning (source-marker removal for English) |
| `src/train_svm.py` | SVM training and evaluation for all three languages |
| `src/train_bert.py` | BERT / mBERT fine-tuning (`--lang en|ur|es`) |
| `src/improve.py` | E5 embeddings and ensemble selection (grouped / nested CV) |
| `src/analysis.py`, `src/thesis_extra.py` | Error analysis, near-duplicates, top features |
| `src/intervals.py`, `src/metrics.py` | Wilson intervals and metric helpers |
| `src/make_figures.py` | Figures in `results/figures/` |
| `app.py` | Gradio demo (SVM models only) |
| `tests/test_project.py` | Fast tests (no download needed for most) |

## Common commands

```bash
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt                      # SVM + demo + tests
pip install -r requirements-bert.txt                 # only for BERT / E5 (large download)
python scripts/download_data.py
python -m pytest -q
cd src && python train_svm.py
python app.py                                        # demo at http://127.0.0.1:7860
./run_all.sh --no-bert                               # full reproduction without the slow BERT runs
```

## Practical limits

- BERT on English needs about 7.5 GB RAM with batch 8 and gradient accumulation 2. Run one BERT job
  at a time on a 16 GB machine.
- Datasets are not committed. `data/README.md` lists sources and licences.
- Keep the versions in `requirements.txt` pinned; they are the versions used for the reported results.
