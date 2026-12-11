"""Accuracy-improvement experiments for Urdu and Spanish (the small datasets).

Candidates
  svm     : TF-IDF word 1-2 + char 2-5 grams, calibrated LinearSVC, C in {0.1, 0.3, 1, 3}
  e5      : multilingual-e5-base sentence embeddings + logistic regression, C in {0.1, 1, 10}
  ens     : weighted average of one svm and one e5 probability, weight in {0.25, 0.5, 0.75}

Selection is done ONLY with inner cross-validation on training data (macro F1 of out-of-fold
predictions). The selected candidate is then refit on all training data and scored once on test.
For transparency the test score of the best candidate of each family (again chosen by inner CV)
is also reported.

Urdu inner CV is grouped: articles with TF-IDF cosine similarity > 0.4 (near-twins, 95% of which
have opposite labels) are kept in the same fold, so validation is not distorted by rewrites.
Spanish uses the same outer 5 folds as the other experiments (nested CV).

Usage: python src/improve.py
"""
import itertools
from pathlib import Path

import numpy as np
import torch
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components
from sklearn.calibration import CalibratedClassifierCV
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold
from transformers import AutoModel, AutoTokenizer

import data
import metrics
import train_svm

E5 = "intfloat/multilingual-e5-base"
CACHE = metrics.RESULTS / "cache"
SVM_C, LR_C, WEIGHTS = [0.1, 0.3, 1.0, 3.0], [0.1, 1.0, 10.0], [0.25, 0.5, 0.75]


def embed(texts, name):
    """Mean-pooled, L2-normalised e5 embeddings (first 512 tokens), cached on disk."""
    CACHE.mkdir(parents=True, exist_ok=True)
    f = CACHE / f"e5_{name}.npy"
    if f.exists():
        return np.load(f)
    tok = AutoTokenizer.from_pretrained(E5); model = AutoModel.from_pretrained(E5).eval()
    out = []
    with torch.no_grad():
        for i in range(0, len(texts), 16):
            b = tok(["query: " + t for t in texts[i:i + 16]], truncation=True, max_length=512, padding=True, return_tensors="pt")
            h = model(**b).last_hidden_state
            m = b["attention_mask"].unsqueeze(-1).float()
            e = (h * m).sum(1) / m.sum(1)
            out.append(torch.nn.functional.normalize(e, dim=-1).numpy())
            print(f"  embedded {min(i + 16, len(texts))}/{len(texts)}", flush=True)
    E = np.vstack(out); np.save(f, E); return E


def fit_svm(texts, y, C):
    return CalibratedClassifierCV(train_svm.pipe("word+char", C), cv=3).fit(texts, y)


def fit_lr(E, y, C):
    return LogisticRegression(C=C, max_iter=5000).fit(E, y)


def base_probs(tr_text, tr_E, tr_y, te_text, te_E):
    """Probabilities of every base config, trained on tr, predicted on te."""
    P = {}
    for C in SVM_C:
        P[("svm", C)] = fit_svm(tr_text, tr_y, C).predict_proba(te_text)[:, 1]
    for C in LR_C:
        P[("e5", C)] = fit_lr(tr_E, tr_y, C).predict_proba(te_E)[:, 1]
    return P


def candidates(P):
    cand = {}
    for k, v in P.items():
        cand[k] = v
    for sc, lc, w in itertools.product(SVM_C, LR_C, WEIGHTS):
        cand[("ens", sc, lc, w)] = w * P[("svm", sc)] + (1 - w) * P[("e5", lc)]
    return cand


def select(text, E, y, splitter, groups=None):
    """Inner CV: out-of-fold probabilities for every candidate; return scores per candidate."""
    oof = {}
    for tr, va in splitter.split(text, y, groups):
        P = base_probs([text[i] for i in tr], E[tr], y[tr], [text[i] for i in va], E[va])
        for k, v in candidates(P).items():
            oof.setdefault(k, np.zeros(len(y)))[va] = v
    return {k: f1_score(y, (v >= 0.5).astype(int), average="macro") for k, v in oof.items()}


def best_by_family(scores):
    fam = {}
    for k, s in scores.items():
        if k[0] not in fam or s > scores[fam[k[0]]]:
            fam[k[0]] = k
    overall = max(scores, key=scores.get)
    return overall, fam


def evaluate(text_tr, E_tr, y_tr, text_te, E_te, y_te, chosen_keys):
    P = base_probs(text_tr, E_tr, y_tr, text_te, E_te)
    C = candidates(P)
    return {str(k): metrics.compute(y_te, (C[k] >= 0.5).astype(int), C[k]) for k in chosen_keys}


def urdu():
    train, test = data.load_urdu()
    E_all = embed(train.text.tolist() + test.text.tolist(), "ur")
    E_tr, E_te = E_all[:len(train)], E_all[len(train):]
    v = TfidfVectorizer(sublinear_tf=True).fit(train.text)
    S = cosine_similarity(v.transform(train.text)); np.fill_diagonal(S, 0)
    _, groups = connected_components(csr_matrix(S > 0.4), directed=False)
    y = train.label.values
    scores = select(train.text.tolist(), E_tr, y, StratifiedGroupKFold(5, shuffle=True, random_state=data.SEED), groups)
    overall, fam = best_by_family(scores)
    keys = sorted(set([overall] + list(fam.values())), key=str)
    res = evaluate(train.text.tolist(), E_tr, y, test.text.tolist(), E_te, test.label.values, keys)
    out = {"selected": str(overall), "inner_cv_macro_f1": {str(k): round(scores[k], 4) for k in keys},
           "test": res, "n_groups": int(groups.max() + 1)}
    print("ur", out, flush=True)
    return out


def spanish():
    d = data.load_spanish(); text = d.text.tolist(); y = d.label.values
    E = embed(text, "es")
    outer = StratifiedKFold(5, shuffle=True, random_state=data.SEED)
    folds_sel, folds_fam, chosen = [], {}, []
    for k, (tr, te) in enumerate(outer.split(text, y)):
        scores = select([text[i] for i in tr], E[tr], y[tr], StratifiedKFold(3, shuffle=True, random_state=data.SEED))
        overall, fam = best_by_family(scores)
        keys = sorted(set([overall] + list(fam.values())), key=str)
        res = evaluate([text[i] for i in tr], E[tr], y[tr], [text[i] for i in te], E[te], y[te], keys)
        folds_sel.append(res[str(overall)]); chosen.append(str(overall))
        for f, key in fam.items():
            folds_fam.setdefault(f, []).append(res[str(key)])
        print("es fold", k + 1, overall, folds_sel[-1], flush=True)
    out = {"selected_per_fold": chosen, "selected": {"folds": folds_sel, "cv_summary": metrics.summarize_folds(folds_sel)},
           "by_family": {f: metrics.summarize_folds(v) for f, v in folds_fam.items()}}
    print("es", out, flush=True)
    return out


if __name__ == "__main__":
    torch.set_num_threads(2)
    metrics.save("improve_ur", urdu())
    metrics.save("improve_es", spanish())
