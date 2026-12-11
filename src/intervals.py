"""95% Wilson score intervals for single test-split accuracies (results/intervals.json).
Spanish uses 5-fold cross-validation: its ± values are fold standard deviations, not intervals."""
import ast, json, math
from pathlib import Path
RES = Path(__file__).resolve().parents[1] / "results"


def wilson(k, n, z=1.959964):
    p = k / n; d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d; h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return round(c - h, 4), round(c + h, 4)


def entry(m):
    cm = m["confusion_matrix[[TN,FP],[FN,TP]]"]; n = sum(map(sum, cm)); k = cm[0][0] + cm[1][1]
    lo, hi = wilson(k, n)
    return {"correct": k, "n": n, "accuracy": round(k / n, 4), "ci95_low": lo, "ci95_high": hi}


out = {}
e = json.loads((RES / "svm_en.json").read_text())
out["en_svm_clean"] = entry(e["text_clean"]["test"]); out["en_svm_raw"] = entry(e["text_raw"]["test"])
out["en_svm_12k"] = entry(e["text_clean"]["test_trained_on_12k_subset"])
out["ur_svm"] = entry(json.loads((RES / "svm_ur.json").read_text())["test"])
iu = json.loads((RES / "improve_ur.json").read_text())
sel = iu["selected"] if "selected" in iu else None
tests = iu.get("test", {})
for k, v in tests.items():
    if "confusion_matrix[[TN,FP],[FN,TP]]" in v:
        out["ur_improve " + k] = entry(v)
for f, name in [("bert_ur.json", "ur_bert"), ("bert_en.json", "en_bert")]:
    if (RES / f).exists():
        out[name] = entry(json.loads((RES / f).read_text())["test"])
(RES / "intervals.json").write_text(json.dumps(out, indent=1))
print(json.dumps(out, indent=1))
