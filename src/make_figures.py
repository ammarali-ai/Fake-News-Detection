"""Draw the figures used in the README and report from results/*.json."""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

R = Path(__file__).resolve().parent.parent / "results"
FIG = R / "figures"; FIG.mkdir(exist_ok=True)
SVM_C, BERT_C, FINAL_C, TEXT, TEXT2, GRID = "#257de0", "#f47230", "#00b894", "#191919", "#666666", "#e6e6e6"
CM = "confusion_matrix[[TN,FP],[FN,TP]]"
plt.rcParams.update({"font.size": 10, "axes.edgecolor": TEXT2, "axes.labelcolor": TEXT, "xtick.color": TEXT2, "ytick.color": TEXT2})


def load(name):
    p = R / f"{name}.json"
    return json.loads(p.read_text()) if p.exists() else None


def headline(res, key):
    """Return (value, std or None) for the main metric of a result file."""
    if res is None:
        return None, None
    if "cv_summary" in res:
        return res["cv_summary"][key]["mean"], res["cv_summary"][key]["std"]
    if "text_clean" in res:
        return res["text_clean"]["test"][key], None
    return res["test"][key], None


def final_result(lang, key):
    """The selected final model per language (chosen without test data)."""
    if lang == "en":
        return headline(load("svm_en"), key)
    if lang == "ur":
        r = load("improve_ur")
        return (r["test"][r["selected"]][key], None) if r else (None, None)
    r = load("improve_es")
    return (r["selected"]["cv_summary"][key]["mean"], r["selected"]["cv_summary"][key]["std"]) if r else (None, None)


def bar_chart(key, label, fname):
    langs = [("en", "English"), ("ur", "Urdu"), ("es", "Spanish")]
    x = np.arange(len(langs)); w = 0.26
    series = [("TF-IDF + SVM", SVM_C, lambda l: headline(load(f"svm_{l}"), key)),
              ("BERT (fine-tuned)", BERT_C, lambda l: headline(load(f"bert_{l}"), key)),
              ("Selected final model", FINAL_C, lambda l: final_result(l, key))]
    fig, ax = plt.subplots(figsize=(6.8, 3.8), dpi=200)
    for si, (name, color, get) in enumerate(series):
        off = (si - 1) * (w + 0.02)
        for xi, (l, _) in zip(x, langs):
            v, sd = get(l)
            if v is None:
                continue
            ax.bar(xi + off, v, w, color=color, zorder=2)
            if sd:
                ax.errorbar(xi + off, v, yerr=sd, color=TEXT2, capsize=2, lw=1, zorder=3)
            ax.text(xi + off, v + (sd or 0) + 0.015, f"{v:.3f}", ha="center", va="bottom", fontsize=7, color=TEXT)
        ax.bar(0, 0, color=color, label=name)
    ax.set_xticks(x, [n for _, n in langs]); ax.set_ylim(0, 1.1); ax.set_ylabel(label)
    ax.yaxis.grid(True, color=GRID, zorder=0); ax.set_axisbelow(True)
    for sp in ["top", "right"]:
        ax.spines[sp].set_visible(False)
    ax.legend(frameon=False, loc="upper center", bbox_to_anchor=(0.5, 1.14), ncol=3, fontsize=8.5)
    ax.text(1.0, -0.15, "Spanish: mean of 5 folds, bar = 1 std. English: source markers removed; English final model = SVM.",
            transform=ax.transAxes, ha="right", fontsize=6.5, color=TEXT2)
    fig.tight_layout(); fig.savefig(FIG / fname); plt.close(fig)


def learning_curve():
    a = load("analysis")
    if not a:
        return
    lc = a["english"]["svm_learning_curve"]
    n = [d["n_train"] for d in lc]; acc = [d["accuracy"] for d in lc]
    fig, ax = plt.subplots(figsize=(5.6, 3.4), dpi=200)
    ax.plot(n, acc, color=SVM_C, lw=2, marker="o", ms=6, zorder=3)
    for xi, yi in zip(n, acc):
        ax.annotate(f"{yi:.3f}", (xi, yi), textcoords="offset points", xytext=(0, 8), ha="center", fontsize=8, color=TEXT)
    ax.set_xscale("log"); ax.set_xticks(n, [f"{v:,}" for v in n]); ax.minorticks_off()
    ax.set_xlabel("training articles (log scale)"); ax.set_ylabel("test accuracy")
    ax.set_ylim(min(acc) - 0.03, 1.0); ax.yaxis.grid(True, color=GRID, zorder=0)
    for sp in ["top", "right"]:
        ax.spines[sp].set_visible(False)
    fig.tight_layout(); fig.savefig(FIG / "learning_curve_en.png"); plt.close(fig)


def confusion(name, title, fname):
    res = load(name)
    if res is None:
        return
    if "folds" in res:
        m = np.sum([f[CM] for f in res["folds"]], axis=0); sub = "summed over 5 folds"
    elif "text_clean" in res:
        m = np.array(res["text_clean"]["test"][CM]); sub = "held-out test split"
    else:
        m = np.array(res["test"][CM]); sub = "held-out test split"
    fig, ax = plt.subplots(figsize=(3.2, 3.0), dpi=200)
    ax.imshow(m, cmap="Blues", vmin=0)
    for i in range(2):
        for j in range(2):
            ax.text(j, i, f"{m[i, j]:,}", ha="center", va="center", fontsize=11,
                    color="white" if m[i, j] > m.max() / 2 else TEXT)
    ax.set_xticks([0, 1], ["real", "fake"]); ax.set_yticks([0, 1], ["real", "fake"])
    ax.set_xlabel("predicted"); ax.set_ylabel("true")
    ax.set_title(f"{title}\n({sub})", fontsize=9, color=TEXT)
    fig.tight_layout(); fig.savefig(FIG / fname); plt.close(fig)


if __name__ == "__main__":
    bar_chart("accuracy", "Accuracy", "accuracy_by_language.png")
    bar_chart("macro_f1", "Macro F1", "macro_f1_by_language.png")
    learning_curve()
    for m, mn in [("svm", "SVM"), ("bert", "BERT")]:
        for l, ln in [("en", "English"), ("ur", "Urdu"), ("es", "Spanish")]:
            confusion(f"{m}_{l}", f"{mn}, {ln}", f"cm_{m}_{l}.png")
    print(sorted(p.name for p in FIG.iterdir()))
