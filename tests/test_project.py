"""Automatic checks. Run with:  python -m pytest -q
Data-dependent tests are skipped if the datasets have not been downloaded."""
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src")); sys.path.insert(0, str(ROOT))
import data  # noqa: E402
import metrics  # noqa: E402

HAVE = lambda f: (data.DATA_DIR / f).exists()


def test_metrics_perfect_and_confusion():
    m = metrics.compute([0, 1, 1, 0], [0, 1, 1, 0], [0.1, 0.9, 0.8, 0.2])
    assert m["accuracy"] == 1.0 and m["roc_auc"] == 1.0
    assert m["confusion_matrix[[TN,FP],[FN,TP]]"] == [[2, 0], [0, 2]]


def test_source_marker_removal():
    t, x = data.remove_source_markers("Big story - The New York Times",
                                      "WASHINGTON (Reuters) - Officials said. Featured image via Getty Images https://x.co @user")
    assert "New York Times" not in t
    assert "Reuters" not in x and "http" not in x and "@user" not in x and "Featured image" not in x


@pytest.mark.skipif(not HAVE("WELFake_Dataset.csv"), reason="WELFake not downloaded")
def test_english_labels_and_split():
    d = data.load_english()
    # label direction: Reuters datelines (raw text) must be almost all in the REAL class (0)
    reuters = d[d.text_raw.str.contains(r"\(Reuters\)")]
    assert (reuters.label == 0).mean() > 0.99
    tr, va, te = data.split_english(d)
    assert len(tr) + len(va) + len(te) == len(d)
    assert not set(te.text_clean) & set(tr.text_clean)


@pytest.mark.skipif(not HAVE("urdu_train.parquet"), reason="Urdu data not downloaded")
def test_urdu_no_overlap():
    tr, te = data.load_urdu()
    assert not set(te.text) & set(tr.text)
    assert set(tr.label) == {0, 1}


@pytest.mark.skipif(not HAVE("spanish_fakedes.csv"), reason="Spanish data not downloaded")
def test_spanish_balanced():
    d = data.load_spanish()
    assert len(d) == 572 and d.label.sum() == 286


def test_language_detection():
    pytest.importorskip("gradio")
    import app
    assert app.detect_language("The government said on Tuesday that the budget is ready.") == "en"
    assert app.detect_language("El gobierno dijo que el presupuesto de la ciudad está listo.") == "es"
    assert app.detect_language("حکومت نے بجٹ کا اعلان کر دیا ہے") == "ur"


@pytest.mark.skipif(not (ROOT / "models" / "svm_ur.joblib").exists(), reason="models not trained")
def test_demo_predicts_probability():
    pytest.importorskip("gradio")
    import app
    probs, info = app.predict("SHOCKING!!! Share this before they delete it, the media is hiding the truth from you.", "English")
    assert abs(probs["fake"] + probs["real"] - 1) < 1e-6 and "Likely" in info
