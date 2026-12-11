"""Loading, cleaning and splitting the three datasets.

English : WELFake (Verma et al., 2021), Zenodo 10.5281/zenodo.4561253, CC BY 4.0
Urdu    : Bend the Truth (Amjad et al., 2020), Hugging Face community-datasets/urdu_fake_news
Spanish : Spanish Fake News Corpus / FakeDeS 2021 test set (Posadas-Duran et al., 2019;
          Gomez-Adorno et al., 2021), Hugging Face mariagrandury/fake_news_corpus_spanish, CC BY 4.0

Every loader returns a DataFrame with columns: text (str), label (int: 1 = fake, 0 = real).
"""
import re
from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split

DATA_DIR = Path(__file__).resolve().parent.parent / "data"
SEED = 42
LABELS = {0: "real", 1: "fake"}

# ---------------------------------------------------------------- English
# Source markers that reveal the publisher rather than the content. Models that
# learn these get near-perfect scores without learning anything about fake news.
_EN_PATTERNS = [
    r"^[^\n]{0,80}?\(Reuters\)\s*[-–—]\s*",      # "WASHINGTON (Reuters) - " dateline
    r"\(Reuters\)",
    r"Featured image[^\n]*",                       # photo credits common in one class
    r"Getty Images",
    r"pic\.twitter\.com/\S+",
    r"https?://\S+",
    r"\bwww\.\S+",
    r"@\w+",
    r"21st Century Wire",
]
_EN_RE = [re.compile(p, flags=re.IGNORECASE) for p in _EN_PATTERNS]
# trailing " - The New York Times", " | Breitbart", " – twitchy.com" in titles
_TITLE_SUFFIX = re.compile(r"\s[-–—|]\s*[^-–—|]{2,45}$")


def remove_source_markers(title: str, text: str) -> tuple[str, str]:
    title = _TITLE_SUFFIX.sub("", title).strip()
    for rx in _EN_RE:
        text = rx.sub(" ", text)
    return title, re.sub(r"\s+", " ", text).strip()


def load_english(path: Path | None = None) -> pd.DataFrame:
    """Returns columns text_raw, text_clean, label (same rows for both text versions)."""
    path = path or DATA_DIR / "WELFake_Dataset.csv"
    d = pd.read_csv(path)
    d["title"] = d["title"].fillna("").astype(str)
    d["text"] = d["text"].fillna("").astype(str)
    # The Zenodo record says 0 = fake, 1 = real, but the file itself has the
    # opposite: 21,266 label-0 rows carry a Reuters dateline vs 16 label-1 rows,
    # and label 0 holds the New York Times articles. We use 1 = fake, 0 = real.
    d["label"] = d["label"].astype(int)
    d["text_raw"] = (d["title"] + ". " + d["text"]).str.strip()
    cleaned = [remove_source_markers(a, b) for a, b in zip(d["title"], d["text"])]
    d["text_clean"] = [(t + ". " + x).strip() for t, x in cleaned]
    d["_body"] = [x for _, x in cleaned]
    d = d[d["_body"].str.split().str.len() >= 20]              # drop empty / stub rows
    key = d["text_clean"].str.lower().str.replace(r"\W+", " ", regex=True).str.strip()
    d = d.assign(_key=key)
    conflict = d.groupby("_key")["label"].transform("nunique") > 1
    d = d[~conflict].drop_duplicates("_key")                    # duplicates out
    return d[["text_raw", "text_clean", "label"]].reset_index(drop=True)


def split_english(d: pd.DataFrame):
    """80 / 10 / 10 stratified split with a fixed seed."""
    train, rest = train_test_split(d, test_size=0.2, stratify=d.label, random_state=SEED)
    val, test = train_test_split(rest, test_size=0.5, stratify=rest.label, random_state=SEED)
    return train.reset_index(drop=True), val.reset_index(drop=True), test.reset_index(drop=True)


# ---------------------------------------------------------------- Urdu
def _clean_urdu(s: str) -> str:
    return re.sub(r"\s+", " ", s.replace("﻿", "")).strip()


def load_urdu():
    """Official train/test split. HF labels: 0 = Fake, 1 = Real -> remapped to 1 = fake."""
    out = []
    for split in ["train", "test"]:
        d = pd.read_parquet(DATA_DIR / f"urdu_{split}.parquet")
        d = pd.DataFrame({"text": d["news"].map(_clean_urdu), "label": 1 - d["label"].astype(int)})
        out.append(d)
    train, test = out
    train = train.drop_duplicates("text")
    test = test.drop_duplicates("text")
    test = test[~test["text"].isin(set(train["text"]))]         # no train/test overlap
    return train.reset_index(drop=True), test.reset_index(drop=True)


# ---------------------------------------------------------------- Spanish
def load_spanish() -> pd.DataFrame:
    """572 balanced news items. CATEGORY True = real, False = fake. Only HEADLINE + TEXT are used
    (the SOURCE column is dropped so the model cannot read the publisher)."""
    d = pd.read_csv(DATA_DIR / "spanish_fakedes.csv")
    cat = d["CATEGORY"].astype(str).str.lower().map({"true": 0, "false": 1})
    text = (d["HEADLINE"].fillna("").astype(str) + ". " + d["TEXT"].fillna("").astype(str))
    d = pd.DataFrame({"text": text.str.replace(r"\s+", " ", regex=True).str.strip(), "label": cat})
    return d.dropna().astype({"label": int}).drop_duplicates("text").reset_index(drop=True)
