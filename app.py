"""Fake News Detector - live demo (English, Urdu, Spanish).

Run:  python app.py   then open http://127.0.0.1:7860
Uses the TF-IDF + SVM models in models/. It judges writing style and word use
learned from public datasets. It does NOT check facts against the real world.
"""
import os
import re
from pathlib import Path

os.environ.setdefault("GRADIO_ANALYTICS_ENABLED", "False")
import gradio as gr
import joblib
import numpy as np

MODELS = Path(__file__).resolve().parent / "models"
LANGS = {"en": "English", "ur": "Urdu", "es": "Spanish"}
_models = {}

ES_WORDS = {"el", "la", "los", "las", "de", "que", "y", "en", "un", "una", "por", "con", "para", "es", "del", "se", "no", "su", "al", "lo"}
EN_WORDS = {"the", "of", "and", "to", "in", "is", "that", "for", "it", "on", "with", "as", "was", "by", "this", "be", "are", "from", "at", "an"}


def detect_language(text: str) -> str:
    letters = [c for c in text if c.isalpha()]
    if letters and sum("؀" <= c <= "ۿ" for c in letters) / len(letters) > 0.3:
        return "ur"
    words = re.findall(r"[a-záéíóúñü]+", text.lower())
    es = sum(w in ES_WORDS for w in words); en = sum(w in EN_WORDS for w in words)
    return "es" if es > en else "en"


def load(lang):
    if lang not in _models:
        path = MODELS / f"svm_{lang}.joblib"
        if not path.exists():
            raise gr.Error(f"Model file {path.name} is missing. Run: python src/train_svm.py")
        _models[lang] = joblib.load(path)
    return _models[lang]


def explain(model, text, n=8):
    """Words in this text that pushed the decision most (from the first calibrated SVM)."""
    pipe = model.calibrated_classifiers_[0].estimator
    vec, svm = pipe.named_steps["tfidf"], pipe.named_steps["svm"]
    x = vec.transform([text])
    contrib = x.multiply(svm.coef_[0]).tocsr()
    names = vec.get_feature_names_out() if hasattr(vec, "get_feature_names_out") else None
    idx, vals = contrib.indices, contrib.data
    if names is None or len(vals) == 0:
        return "", ""
    keep = np.array([not names[i].startswith("char__") for i in idx])   # show whole words only
    idx, vals = idx[keep], vals[keep]
    order = np.argsort(vals)
    fake = [names[i].split("__")[-1] for i, v in zip(idx[order[::-1]], vals[order[::-1]]) if v > 0][:n]
    real = [names[i].split("__")[-1] for i, v in zip(idx[order], vals[order]) if v < 0][:n]
    return ", ".join(fake), ", ".join(real)


def predict(text, lang_choice):
    text = (text or "").strip()
    if len(text.split()) < 5:
        raise gr.Error("Please paste at least one full sentence (ideally a whole news article).")
    lang = detect_language(text) if lang_choice == "Auto-detect" else {v: k for k, v in LANGS.items()}[lang_choice]
    model = load(lang)
    p_fake = float(model.predict_proba([text])[0][list(model.classes_).index(1)])
    fake_words, real_words = explain(model, text)
    verdict = "Likely FAKE" if p_fake >= 0.5 else "Likely REAL"
    details = (f"**Language used:** {LANGS[lang]}  \n**Fake probability:** {p_fake:.0%}  \n"
               f"**Words pushing towards fake:** {fake_words or '-'}  \n"
               f"**Words pushing towards real:** {real_words or '-'}\n\n"
               "_Research demo. The model learned writing patterns from public datasets; "
               "it does not check facts. Always verify with a trusted fact-checker._")
    return {"fake": p_fake, "real": 1 - p_fake}, f"### {verdict}\n\n" + details


EXAMPLES = [
    ["SHOCKING!!! Doctors don't want you to know this one simple trick that cures diabetes overnight. "
     "Share before they delete it! The mainstream media is hiding the truth from you.", "Auto-detect"],
    ["The central bank kept its benchmark interest rate unchanged on Tuesday, citing stable inflation "
     "and moderate growth, according to a statement released after the monetary policy committee met.", "Auto-detect"],
    ["حکومت نے اعلان کیا ہے کہ آئندہ مالی سال کے بجٹ میں تعلیم کے شعبے کے لیے مختص رقم میں اضافہ کیا جائے گا، "
     "وزارت خزانہ کے ترجمان نے بتایا کہ اس سلسلے میں تجاویز تیار کر لی گئی ہیں۔", "Auto-detect"],
    ["Un estudio secreto demuestra que beber agua con limón cura el cáncer en solo tres días, "
     "pero las farmacéuticas no quieren que lo sepas. ¡Compártelo antes de que lo borren!", "Auto-detect"],
]

with gr.Blocks(title="Fake News Detector", analytics_enabled=False) as demo:
    gr.Markdown("# Fake News Detector\nEnglish, Urdu and Spanish. Paste a news article and press **Check**.")
    with gr.Row():
        with gr.Column(scale=3):
            box = gr.Textbox(lines=10, label="News text")
            lang = gr.Dropdown(["Auto-detect", "English", "Urdu", "Spanish"], value="Auto-detect", label="Language")
            btn = gr.Button("Check", variant="primary")
        with gr.Column(scale=2):
            probs = gr.Label(label="Result")
            info = gr.Markdown()
    btn.click(predict, [box, lang], [probs, info])
    gr.Examples(EXAMPLES, [box, lang])

if __name__ == "__main__":
    import sys
    demo.launch(inbrowser="--no-browser" not in sys.argv)   # opens the browser once the server is ready
