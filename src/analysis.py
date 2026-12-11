"""Extra analyses requested by the QA standard and used in the reports.

1. Simple baselines for every language: majority class, length-only logistic regression,
   TF-IDF + multinomial Naive Bayes, TF-IDF + logistic regression.
2. English duplicate / near-duplicate check between test and training split
   (TF-IDF cosine >= 0.9), and SVM results with near-duplicates removed from the test split.
3. English SVM over 5 different random 80/10/10 splits (variance across seeds).
4. English SVM learning curve (training size vs test accuracy).
5. Urdu SVM accuracy per news domain; Spanish SVM accuracy per topic (out-of-fold).

Usage: python src/analysis.py
"""
import numpy as np
import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler

import data
import metrics
import train_svm


def length_feats(texts):
    t = pd.Series(list(texts))
    return np.c_[np.log1p(t.str.len()), np.log1p(t.str.split().str.len())]


def baselines():
    return {
        "majority class": lambda: DummyClassifier(strategy="most_frequent"),
        "length only (logistic regression)": lambda: Pipeline([("f", FunctionTransformer(length_feats)), ("s", StandardScaler()), ("lr", LogisticRegression())]),
        "TF-IDF + Naive Bayes": lambda: Pipeline([("tfidf", train_svm.word_vec()), ("nb", MultinomialNB(alpha=0.1))]),
        "TF-IDF + logistic regression": lambda: Pipeline([("tfidf", train_svm.word_vec()), ("lr", LogisticRegression(C=10, max_iter=3000))]),
    }


def score_of(model, X):
    return model.predict_proba(X)[:, 1] if hasattr(model, "predict_proba") else None


def run_baselines():
    out = {}
    d = data.load_english(); tr, _, te = data.split_english(d)
    out["en"] = {}
    for name, mk in baselines().items():
        m = mk().fit(tr.text_clean, tr.label)
        out["en"][name] = metrics.compute(te.label, m.predict(te.text_clean), score_of(m, te.text_clean))
    utr, ute = data.load_urdu(); out["ur"] = {}
    for name, mk in baselines().items():
        m = mk().fit(utr.text, utr.label)
        out["ur"][name] = metrics.compute(ute.label, m.predict(ute.text), score_of(m, ute.text))
    es = data.load_spanish(); out["es"] = {}
    skf = StratifiedKFold(5, shuffle=True, random_state=data.SEED)
    for name, mk in baselines().items():
        folds = []
        for a, b in skf.split(es.text, es.label):
            m = mk().fit(es.text.iloc[a], es.label.iloc[a])
            folds.append(metrics.compute(es.label.iloc[b], m.predict(es.text.iloc[b]), score_of(m, es.text.iloc[b])))
        out["es"][name] = metrics.summarize_folds(folds)
    print("baselines", out, flush=True)
    return out


def english_checks():
    d = data.load_english(); tr, va, te = data.split_english(d)
    out = {}
    # exact duplicates (normalised) between test and train: removed by construction, verify
    norm = lambda s: s.str.lower().str.replace(r"\W+", " ", regex=True).str.strip()
    out["exact_duplicates_test_in_train"] = int(norm(te.text_clean).isin(set(norm(tr.text_clean))).sum())
    out["exact_duplicates_raw_before_cleaning"] = None
    vec = TfidfVectorizer(sublinear_tf=True, min_df=2, max_features=300_000).fit(tr.text_clean)
    A, B = vec.transform(te.text_clean), vec.transform(tr.text_clean)
    best = np.zeros(A.shape[0])
    for i in range(0, A.shape[0], 500):
        best[i:i + 500] = (A[i:i + 500] @ B.T).max(axis=1).toarray().ravel()
    near = best >= 0.9
    out["near_duplicates_test_vs_train_cos>=0.9"] = int(near.sum())
    out["near_duplicate_share"] = round(float(near.mean()), 4)
    out["median_nearest_train_similarity"] = round(float(np.median(best)), 4)
    C = 1.0
    p = train_svm.pipe("word", C).fit(tr.text_clean, tr.label)
    pred = p.predict(te.text_clean); dec = p.decision_function(te.text_clean)
    out["svm_full_test"] = metrics.compute(te.label, pred, dec)
    keep = ~near
    out["svm_test_without_near_duplicates"] = metrics.compute(te.label[keep], pred[keep], dec[keep])
    # variance over 5 split seeds
    seeds = []
    for s in [1, 2, 3, 4, 5]:
        a, b = train_test_split(d, test_size=0.1, stratify=d.label, random_state=s)
        q = train_svm.pipe("word", C).fit(a.text_clean, a.label)
        seeds.append(metrics.compute(b.label, q.predict(b.text_clean), q.decision_function(b.text_clean)))
    out["svm_5_split_seeds"] = {"folds": seeds, "summary": metrics.summarize_folds(seeds)}
    # learning curve
    lc = []
    for n in [1000, 3000, 12000, len(tr)]:
        sub = tr.sample(n=n, random_state=data.SEED) if n < len(tr) else tr
        q = train_svm.pipe("word", C).fit(sub.text_clean, sub.label)
        lc.append({"n_train": n, **metrics.compute(te.label, q.predict(te.text_clean))})
    out["svm_learning_curve"] = lc
    print("english checks", {k: v for k, v in out.items() if k != "svm_5_split_seeds"}, flush=True)
    return out


def per_group():
    out = {}
    # Urdu: categories from the raw parquet, aligned on cleaned text
    raw = pd.read_parquet(data.DATA_DIR / "urdu_test.parquet")
    raw["text"] = raw["news"].map(data._clean_urdu)
    cats = dict(zip(raw.text, raw.category.map({0: "business", 1: "health", 2: "sports", 3: "technology", 4: "showbiz"})))
    utr, ute = data.load_urdu()
    m = train_svm.pipe("word+char", 3.0).fit(utr.text, utr.label)
    ute = ute.assign(pred=m.predict(ute.text), cat=ute.text.map(cats))
    out["ur_test_accuracy_by_domain"] = {c: {"n": int(len(g)), "accuracy": round(float((g.pred == g.label).mean()), 4)}
                                         for c, g in ute.groupby("cat")}
    # Spanish: topic from raw csv, out-of-fold predictions with the final SVM config
    raw = pd.read_csv(data.DATA_DIR / "spanish_fakedes.csv")
    es = data.load_spanish()
    topics = (raw["HEADLINE"].fillna("").astype(str) + ". " + raw["TEXT"].fillna("").astype(str)).str.replace(r"\s+", " ", regex=True).str.strip()
    tmap = dict(zip(topics, raw["TOPICS"]))
    oof = np.zeros(len(es), dtype=int)
    for a, b in StratifiedKFold(5, shuffle=True, random_state=data.SEED).split(es.text, es.label):
        q = train_svm.pipe("word+char", 0.3).fit(es.text.iloc[a], es.label.iloc[a]); oof[b] = q.predict(es.text.iloc[b])
    es = es.assign(pred=oof, topic=es.text.map(tmap))
    out["es_oof_accuracy_by_topic"] = {t: {"n": int(len(g)), "accuracy": round(float((g.pred == g.label).mean()), 4)}
                                       for t, g in es.groupby("topic") if len(g) >= 10}
    # length confound check: median words by label
    out["median_words_by_label"] = {
        "en": data.load_english().assign(w=lambda x: x.text_clean.str.split().str.len()).groupby("label").w.median().to_dict(),
        "ur": utr.assign(w=utr.text.str.split().str.len()).groupby("label").w.median().to_dict(),
        "es": data.load_spanish().assign(w=lambda x: x.text.str.split().str.len()).groupby("label").w.median().to_dict()}
    print("per group", out, flush=True)
    return out


if __name__ == "__main__":
    metrics.save("analysis", {"baselines": run_baselines(), "english": english_checks(), "groups": per_group()})
