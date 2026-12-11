import json
from pathlib import Path

import numpy as np
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score,
                             precision_score, recall_score, roc_auc_score)

RESULTS = Path(__file__).resolve().parent.parent / "results"


def compute(y_true, y_pred, score=None) -> dict:
    y_true, y_pred = np.asarray(y_true), np.asarray(y_pred)
    m = {
        "n": int(len(y_true)),
        "accuracy": accuracy_score(y_true, y_pred),
        "precision_fake": precision_score(y_true, y_pred, pos_label=1, zero_division=0),
        "recall_fake": recall_score(y_true, y_pred, pos_label=1, zero_division=0),
        "f1_fake": f1_score(y_true, y_pred, pos_label=1, zero_division=0),
        "macro_f1": f1_score(y_true, y_pred, average="macro", zero_division=0),
        "confusion_matrix[[TN,FP],[FN,TP]]": confusion_matrix(y_true, y_pred, labels=[0, 1]).tolist(),
    }
    if score is not None and len(set(y_true.tolist())) == 2:
        m["roc_auc"] = roc_auc_score(y_true, score)
    return {k: (round(float(v), 4) if isinstance(v, (float, np.floating)) else v) for k, v in m.items()}


def summarize_folds(folds: list[dict]) -> dict:
    keys = [k for k in folds[0] if isinstance(folds[0][k], float)]
    return {k: {"mean": round(float(np.mean([f[k] for f in folds])), 4),
                "std": round(float(np.std([f[k] for f in folds])), 4)} for k in keys}


def save(name: str, obj: dict):
    RESULTS.mkdir(exist_ok=True)
    (RESULTS / f"{name}.json").write_text(json.dumps(obj, indent=2, ensure_ascii=False))
