"""TF-IDF + linear SVM baselines for English, Urdu and Spanish.

Model selection (C and feature set) uses only training data (validation split or
inner cross-validation); the test data is touched once, at the end.
Also saves calibrated models to models/ for the demo app.

Usage: python src/train_svm.py
"""
import time

import joblib
import numpy as np
from sklearn.calibration import CalibratedClassifierCV
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.pipeline import FeatureUnion, Pipeline
from sklearn.svm import LinearSVC

import data
import metrics

MODELS = metrics.RESULTS.parent / "models"
C_GRID = [0.1, 0.3, 1.0, 3.0]


def word_vec():
    return TfidfVectorizer(ngram_range=(1, 2), min_df=2, max_df=0.9, sublinear_tf=True, max_features=200_000)


def word_char_vec():
    return FeatureUnion([
        ("word", word_vec()),
        ("char", TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 5), min_df=2, sublinear_tf=True, max_features=200_000)),
    ])


def pipe(features="word", C=1.0):
    return Pipeline([("tfidf", word_vec() if features == "word" else word_char_vec()),
                     ("svm", LinearSVC(C=C, max_iter=5000))])


def grid():
    return GridSearchCV(pipe(), {"tfidf": [word_vec(), word_char_vec()], "svm__C": C_GRID},
                        cv=StratifiedKFold(3, shuffle=True, random_state=data.SEED), scoring="f1_macro", n_jobs=1)


def top_terms(p, n=20):
    vec, svm = p.named_steps["tfidf"], p.named_steps["svm"]
    names = np.array(vec.get_feature_names_out()); w = svm.coef_[0]
    o = np.argsort(w)
    return {"fake": names[o[::-1][:n]].tolist(), "real": names[o[:n]].tolist()}


def english():
    d = data.load_english()
    train, val, test = data.split_english(d)
    out = {}
    for version in ["text_raw", "text_clean"]:
        best = None
        for C in C_GRID:  # word n-grams only for English (char n-grams on 50k long articles are too heavy)
            p = pipe("word", C).fit(train[version], train.label)
            f = metrics.compute(val.label, p.predict(val[version]))["macro_f1"]
            print("en", version, "C", C, "val macro-F1", f, flush=True)
            if best is None or f > best[0]:
                best = (f, C, p)
        f, C, p = best
        res = {"chosen_C": C, "val_macro_f1": f, "n_train": len(train),
               "test": metrics.compute(test.label, p.predict(test[version]), p.decision_function(test[version]))}
        if version == "text_clean":
            res["top_terms"] = top_terms(p)
            sub = train.sample(n=12000, random_state=data.SEED)   # same subset as BERT
            p12 = pipe("word", C).fit(sub[version], sub.label)
            res["test_trained_on_12k_subset"] = metrics.compute(test.label, p12.predict(test[version]), p12.decision_function(test[version]))
            final = CalibratedClassifierCV(pipe("word", C), cv=3).fit(train[version], train.label)
            joblib.dump(final, MODELS / "svm_en.joblib", compress=3)
        out[version] = res
        print("en", version, res["test"], flush=True)
    return out


def urdu():
    train, test = data.load_urdu()
    g = grid().fit(train.text, train.label)
    p = g.best_estimator_
    res = {"best_params": {"features": "word" if isinstance(g.best_params_["tfidf"], TfidfVectorizer) else "word+char",
                           "C": g.best_params_["svm__C"]},
           "inner_cv_macro_f1": round(g.best_score_, 4), "n_train": len(train),
           "test": metrics.compute(test.label, p.predict(test.text), p.decision_function(test.text))}
    if res["best_params"]["features"] == "word":
        res["top_terms"] = top_terms(p)
    final = CalibratedClassifierCV(pipe(res["best_params"]["features"], res["best_params"]["C"]), cv=3).fit(train.text, train.label)
    joblib.dump(final, MODELS / "svm_ur.joblib", compress=3)
    print("ur", res, flush=True)
    return res


def spanish():
    d = data.load_spanish()
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=data.SEED)  # same folds as BERT
    folds, chosen = [], []
    for k, (tr, te) in enumerate(skf.split(d.text, d.label)):
        g = grid().fit(d.text.iloc[tr], d.label.iloc[tr])
        p = g.best_estimator_
        feats = "word" if isinstance(g.best_params_["tfidf"], TfidfVectorizer) else "word+char"
        chosen.append({"features": feats, "C": g.best_params_["svm__C"]})
        folds.append(metrics.compute(d.label.iloc[te], p.predict(d.text.iloc[te]), p.decision_function(d.text.iloc[te])))
        print("es fold", k + 1, chosen[-1], folds[-1], flush=True)
    g = grid().fit(d.text, d.label)
    feats = "word" if isinstance(g.best_params_["tfidf"], TfidfVectorizer) else "word+char"
    final = CalibratedClassifierCV(pipe(feats, g.best_params_["svm__C"]), cv=3).fit(d.text, d.label)
    joblib.dump(final, MODELS / "svm_es.joblib", compress=3)
    return {"n": len(d), "chosen_per_fold": chosen, "folds": folds, "cv_summary": metrics.summarize_folds(folds),
            "final_model": {"features": feats, "C": g.best_params_["svm__C"]}}


if __name__ == "__main__":
    MODELS.mkdir(exist_ok=True)
    t = time.time()
    for name, fn in [("svm_ur", urdu), ("svm_es", spanish), ("svm_en", english)]:
        metrics.save(name, fn())
    print("total minutes", round((time.time() - t) / 60, 1))
