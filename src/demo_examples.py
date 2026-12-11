"""Runs the demo's own predict() on its built-in examples and lists the strongest Spanish SVM terms.
Output: results/demo_examples.json (descriptive only; nothing is selected here)."""
import json, sys
from pathlib import Path
import numpy as np
import joblib
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import app  # noqa: E402

out = {"examples": []}
for text, choice in app.EXAMPLES:
    lang = app.detect_language(text)
    probs, info = app.predict(text, choice)
    model = app.load(lang)
    fw, rw = app.explain(model, text)
    out["examples"].append({"language": lang, "p_fake": round(probs["fake"], 3),
                            "verdict": "Likely FAKE" if probs["fake"] >= 0.5 else "Likely REAL",
                            "fake_words": fw, "real_words": rw, "start": " ".join(text.split()[:12]) + " ..."})
# strongest word features of the Spanish demo model (first calibrated SVM)
pipe = joblib.load(ROOT / "models" / "svm_es.joblib").calibrated_classifiers_[0].estimator
vec, svm = pipe.named_steps["tfidf"], pipe.named_steps["svm"]
names = vec.get_feature_names_out(); w = svm.coef_[0]
word = np.array([not n.startswith("char__") for n in names])
idx = np.where(word)[0]
o = idx[np.argsort(w[idx])]
out["es_top_fake"] = [names[i].split("__")[-1] for i in o[::-1][:20]]
out["es_top_real"] = [names[i].split("__")[-1] for i in o[:20]]
(ROOT / "results" / "demo_examples.json").write_text(json.dumps(out, indent=2, ensure_ascii=False))
print(json.dumps(out, indent=1, ensure_ascii=False))
