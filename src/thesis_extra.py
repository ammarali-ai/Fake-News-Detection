"""Extra descriptive statistics used in the thesis (results/thesis_extra.json).

Nothing here selects a model. The decision threshold for the English demo model is
chosen on the validation split only and then reported once on the test split.
"""
import json
import numpy as np
import pandas as pd
import joblib
from sklearn.metrics import precision_score, recall_score, f1_score, accuracy_score
import data

from pathlib import Path

MODELS = Path(__file__).resolve().parents[1] / "models"


def words(s):
    return s.str.split().str.len()


def quart(x):
    q = np.percentile(x, [25, 50, 75])
    return {"q1": float(q[0]), "median": float(q[1]), "q3": float(q[2]), "mean": round(float(np.mean(x)), 1)}


def lengths(df, col):
    w = words(df[col])
    return {"fake": quart(w[df.label == 1]), "real": quart(w[df.label == 0])}


def main():
    out = {}
    en = data.load_english()
    tr, va, te = data.split_english(en)
    ur_tr, ur_te = data.load_urdu()
    es = data.load_spanish()
    out["length_words"] = {"en": lengths(en, "text_clean"),
                           "ur": lengths(ur_tr, "text"),  # training split, as in analysis.py
                           "es": lengths(es, "text")}
    # label balance per Urdu domain / Spanish topic
    ur_all = pd.concat([ur_tr.assign(split="train"), ur_te.assign(split="test")])
    if "domain" in ur_all.columns:
        out["ur_domain_counts"] = {k: {"fake": int((g.label == 1).sum()), "real": int((g.label == 0).sum())}
                                   for k, g in ur_all.groupby("domain")}
    if "topic" in es.columns:
        out["es_topic_counts"] = {k: {"fake": int((g.label == 1).sum()), "real": int((g.label == 0).sum())}
                                  for k, g in es.groupby("topic")}
    # threshold analysis for the calibrated English model (demo model)
    m = joblib.load(MODELS / "svm_en.joblib")
    pv = m.predict_proba(va.text_clean)[:, 1]
    pt = m.predict_proba(te.text_clean)[:, 1]
    rows = []
    for t in [0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]:
        yv, yt = (pv >= t).astype(int), (pt >= t).astype(int)
        rows.append({"threshold": t,
                     "val_precision_fake": round(precision_score(va.label, yv), 4),
                     "val_recall_fake": round(recall_score(va.label, yv), 4),
                     "val_macro_f1": round(f1_score(va.label, yv, average="macro"), 4),
                     "test_accuracy": round(accuracy_score(te.label, yt), 4),
                     "test_precision_fake": round(precision_score(te.label, yt), 4),
                     "test_recall_fake": round(recall_score(te.label, yt), 4),
                     "test_macro_f1": round(f1_score(te.label, yt, average="macro"), 4)})
    out["en_threshold"] = rows
    # reliability: mean predicted probability vs observed fake share in 5 bins (test)
    bins = np.linspace(0, 1, 6)
    idx = np.clip(np.digitize(pt, bins) - 1, 0, 4)
    out["en_calibration"] = [{"bin": f"{bins[i]:.1f}-{bins[i+1]:.1f}", "n": int((idx == i).sum()),
                              "mean_prob": round(float(pt[idx == i].mean()), 3) if (idx == i).any() else None,
                              "fake_share": round(float(te.label.values[idx == i].mean()), 3) if (idx == i).any() else None}
                             for i in range(5)]
    # most confident English errors (first 14 words only)
    te = te.assign(p=pt)
    fn = te[(te.label == 1) & (te.p < 0.5)].sort_values("p").head(5)
    fp = te[(te.label == 0) & (te.p >= 0.5)].sort_values("p", ascending=False).head(5)
    snip = lambda s: " ".join(s.split()[:14]) + " ..."
    out["en_errors"] = {"fake_called_real": [{"p_fake": round(float(r.p), 3), "start": snip(r.text_clean)} for r in fn.itertuples()],
                        "real_called_fake": [{"p_fake": round(float(r.p), 3), "start": snip(r.text_clean)} for r in fp.itertuples()]}
    out["en_error_counts"] = {"fake_called_real": int(((te.label == 1) & (te.p < 0.5)).sum()),
                              "real_called_fake": int(((te.label == 0) & (te.p >= 0.5)).sum())}
    p = Path(__file__).resolve().parents[1] / "results" / "thesis_extra.json"
    p.write_text(json.dumps(out, indent=2, ensure_ascii=False))
    print(json.dumps(out, indent=1, ensure_ascii=False)[:4000])


if __name__ == "__main__":
    main()
