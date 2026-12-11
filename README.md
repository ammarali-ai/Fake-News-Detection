# Multilingual Fake News Detection (English, Urdu, Spanish)

**Author:** Muhammad Ammar Ali · **Date:** December 2026 · **Status:** portfolio research project (AI-assisted, see below)

This project detects likely fake news articles in **English, Urdu and Spanish** from their text. It
compares simple baselines, **TF-IDF + linear SVM**, fine-tuned **BERT** models (English BERT,
multilingual BERT; a Spanish BETO option is included but was not run) and ensembles with **multilingual E5 sentence embeddings**, on three
public datasets. It also checks what the models really learn (publisher cues, duplicates, rewritten
article pairs, article length) and includes a small web demo. Every number below is read from the
files in `results/`, produced by running the code in this repository.

![Accuracy by language](results/figures/accuracy_by_language.png)

## Results

| Language | Data | Model | Accuracy | Macro F1 |
|---|---|---|---|---|
| English | WELFake, test split n = 6,193 | SVM, source markers removed **(final)** | 0.965 | 0.965 |
| English | same | SVM, raw text (markers kept) | 0.971 | 0.971 |
| English | same | BERT (bert-base-uncased), 12k-article subset, 1 epoch | 0.980 | 0.980 |
| Urdu | Bend the Truth, test split n = 260 | SVM (word + char n-grams) | 0.831 | 0.822 |
| Urdu | same | Multilingual BERT | 0.808 | 0.798 |
| Urdu | same | Ensemble SVM + E5, chosen by grouped CV **(final)**; one article more than the SVM | 0.835 | 0.827 |
| Spanish | FakeDeS, 5-fold CV, n = 572 | SVM | 0.724 ± 0.050 | 0.723 ± 0.050 |
| Spanish | same | Multilingual BERT | 0.717 ± 0.037 | 0.714 ± 0.037 |
| Spanish | same | Ensemble SVM + E5, chosen by nested CV (ensemble in every fold) **(final)** | 0.773 ± 0.048 | 0.772 ± 0.048 |

Rounded to 3 decimals. Spanish values are mean ± standard deviation over the same 5 folds.
Model choices were made with training/validation data only. One exception: for Urdu, grouped
cross-validation was adopted after a first Urdu test score had been seen (explained in the reports), so
the Urdu test set is not a fully untouched hold-out. 95% Wilson intervals of the test accuracies:
English 96.0–96.9%, Urdu 78.5–87.5% (`results/intervals.json`). Spanish ± values are
standard deviations over folds, not intervals. BERT models were not candidates in the Spanish nested selection.
Full metrics (precision, recall, F1 for the fake class, ROC-AUC) are in `results/*.json` and in the reports.

**How to read these numbers**

- **English is high mainly because of outlet style.** WELFake labels whole websites as reliable or
  not. Removing obvious source markers (Reuters datelines, "- The New York Times", image credits,
  links) lowers accuracy only from 97.1% to 96.5%, and the strongest remaining
  features are still house-style words ("said", "on Tuesday" vs "via", "read more", "video").
  148 test articles (2.4%) have a near-duplicate in training; removing them gives 96.4%.
- **WELFake label coding:** the Zenodo page says 0 = fake, 1 = real, but the file is the other way
  round (21,266 label-0 rows carry a Reuters dateline vs 16 label-1 rows). This project uses 1 = fake.
- **Urdu:** many fake articles in Bend the Truth are rewrites of real ones, so random cross-validation
  is misleading. Model selection uses grouped cross-validation instead.
- The models judge **writing style, not facts**.

**Comparison with the earlier CV claim.** The author's CV describes a 2024 version of this project
as reaching "90% accuracy". That figure could not be checked (the original code and results are not
available) and is not reproduced here: the rebuilt results are 96.5% (English),
83.5% (Urdu) and 77.3% (Spanish, 5-fold mean). These December 2026 results must not be
presented as the 2024 results.

## The demo

The demo uses the small calibrated **SVM** models in `models/` (3 to 12 MB, instant on any laptop),
not the BERT or ensemble models, so its probabilities come from the SVM rows above. It detects the
language automatically, shows a fake probability and lists the words that pushed the decision.

### Windows, step by step

1. Install Python: get the free **"Python Install Manager"** from the Microsoft Store (search
   "Python Install Manager") or from https://www.python.org/downloads/ . If it asks whether to add
   Python to PATH, answer **yes**. If you already have Python 3.11 or newer, skip this.
2. Make a folder `C:\AdlNexa`, right-click the zip, choose **Extract All** and extract it there, so the
   project is in `C:\AdlNexa\fake-news-detection`. (Avoid Documents or Desktop if they sync to OneDrive.)
3. Double-click `run_demo.bat`. If Windows shows "Windows protected your PC", click **More info**,
   then **Run anyway** (this appears for any downloaded script). The first run installs the packages
   (a few minutes).
4. Your browser opens at http://127.0.0.1:7860 when the demo is ready. Paste a news article and press **Check**.

### Any operating system

```bash
pip install -r requirements.txt
python app.py            # then open http://127.0.0.1:7860
```

## Reproduce every result

```bash
# Windows: double-click run_all.bat   (add --no-bert to skip the slow BERT runs)
./run_all.sh               # or: ./run_all.sh --no-bert
```

This downloads the data (checking SHA-256 hashes), runs the automatic tests, runs every experiment,
draws the figures, records package versions in `results/environment.json` and saves
`results/run_all.log`. The SVM and ensemble parts take about 20 to 30 minutes on a laptop; BERT takes
several hours on a CPU (minutes on a GPU, for example free Google Colab).

Individual steps:

```bash
pip install -r requirements-bert.txt
python scripts/download_data.py
python -m pytest -q
python src/train_svm.py
python src/improve.py
python src/analysis.py
python src/thesis_extra.py     # calibration, thresholds, length statistics, error examples
python src/demo_examples.py    # demo output for its built-in examples
python src/intervals.py        # 95% Wilson intervals (run after the BERT steps)
python src/train_bert.py --lang ur      # also: es, es_beto, en (add --full on a GPU)
python src/make_figures.py
```

## Project structure

```
app.py                    Gradio web demo (SVM models)
run_demo.bat              one-click demo for Windows
run_all.bat, run_all.sh   one-command reproduction of all results
src/data.py               loading, label check, cleaning (source-marker removal), splits
src/train_svm.py          TF-IDF + linear SVM experiments, demo models
src/train_bert.py         BERT / multilingual BERT / BETO fine-tuning
src/improve.py            E5 embeddings, grouped / nested model selection, ensembles
src/analysis.py           baselines, duplicate checks, split seeds, learning curve, per-topic results
src/thesis_extra.py       calibration, threshold table, length statistics, error examples
src/demo_examples.py      demo output for the built-in examples, strongest Spanish terms
src/intervals.py          95% Wilson intervals for single test-split accuracies
src/record_environment.py package versions -> results/environment.json
src/metrics.py            metrics and results files
src/make_figures.py       charts and confusion matrices
scripts/download_data.py  data download with SHA-256 checks
scripts/run_steps.bat     the steps run by run_all.bat
tests/test_project.py     automatic tests (pytest)
results/                  JSON results, predictions, logs, figures
models/                   calibrated SVM models used by the demo
docs/                     project report (PDF)
```

## Data and licences

| Dataset | Language | Articles used | Licence | Source |
|---|---|---|---|---|
| WELFake (Verma et al., 2021) | English | 61,924 (after cleaning) | CC BY 4.0 | https://doi.org/10.5281/zenodo.4561253 |
| Bend the Truth (Amjad et al., 2020) | Urdu | 894 | No formal licence; authors allow free use with citation. Ask the authors before any commercial use. | https://huggingface.co/datasets/community-datasets/urdu_fake_news |
| Spanish Fake News Corpus / FakeDeS (Posadas-Durán et al., 2019; Gómez-Adorno et al., 2021) | Spanish | 572 | CC BY 4.0 | https://huggingface.co/datasets/mariagrandury/fake_news_corpus_spanish |

Pre-trained models: bert-base-uncased and bert-base-multilingual-cased (Apache-2.0),
BETO dccuchile/bert-base-spanish-wwm-cased (CC BY 4.0 per its authors; optional, not run for the reports), intfloat/multilingual-e5-base (MIT).
The data are not stored in this repository; `scripts/download_data.py` fetches them.

## How to cite

If you use this code, cite the datasets above and this repository:

```
Muhammad Ammar Ali (2026). Multilingual Fake News Detection in English, Urdu and Spanish.
Portfolio research project (AI-assisted). Code repository: link to be added on publication.
```

Dataset references:

- P. K. Verma, P. Agrawal, I. Amorim, R. Prodan, "WELFake: Word embedding over linguistic features for fake news detection," IEEE TCSS 8(4):881-893, 2021. doi:10.1109/TCSS.2021.3068519
- M. Amjad et al., "'Bend the truth': Benchmark dataset for fake news detection in Urdu language and its evaluation," J. Intelligent & Fuzzy Systems 39(2):2457-2469, 2020. doi:10.3233/JIFS-179905
- J.-P. Posadas-Durán et al., "Detection of fake news in a new corpus for the Spanish language," J. Intelligent & Fuzzy Systems 36(5):4869-4876, 2019. doi:10.3233/JIFS-179034

## Limitations

Style-based detection only (no fact checking); English results reflect WELFake's sources; the Urdu
and Spanish datasets are small; BERT was trained on a CPU with reduced settings and one seed. See the
project report in `docs/` for details.

## Use of AI tools

This project was carried out with substantial assistance from an AI system, Claude (Anthropic), in December 2026, working as an AI assistant inside the author's own AI-run company workspace.

**What the AI did:** it searched for the datasets and checked their licences; found and verified the WELFake label inversion; wrote all the code (data loading, cleaning, experiments, demo, tests and scripts); ran every experiment on a cloud computer; produced the figures and tables from the saved results files; searched for and verified the references against Crossref, arXiv and publisher pages; and drafted this document.

**What the author did:** the author set the goal and scope (three languages, SVM and BERT, matching earlier work), required honest reporting and free tools only, approved network access for downloading the data, and directed the project.

**What has not yet been done:** at the time of writing, the author has not yet personally re-run the code or reviewed every section. Before this document is used for any application, the author must read it in full, run the code (run_all.bat) and confirm that the results match. Until then the document should be treated as AI-generated work directed by the author.

**Integrity:** all reported numbers come from running the accompanying code; none was typed by hand or edited after the test data was seen. For Urdu, the validation protocol (grouped cross-validation) was introduced after a first test score had been seen; this is stated where the Urdu results are reported. This document is portfolio and research-preparation work. It must not be submitted to a university, journal or examiner as the author's own unaided work; any such use must follow the institution's policy on AI tools and include this statement.

## Documents and earlier version

The full project report is in [`docs/Fake_News_Detection_Project_Report.pdf`](docs/Fake_News_Detection_Project_Report.pdf). The repository's first version (a 2026 multilingual BERT demo) is kept unchanged at the git tag [`v1-original`](../../tree/v1-original).

## Licence

Code: MIT (see `LICENSE`). Datasets and pre-trained models keep their own licences (above).
