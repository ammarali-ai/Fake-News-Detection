"""Fine-tune BERT on each language and measure test performance.

English : bert-base-uncased, trained on a fixed random 12,000-article subset of the
          training split (CPU budget), 1 epoch, evaluated on the full held-out test split.
Urdu    : bert-base-multilingual-cased, official train/test split, 4 epochs.
Spanish : bert-base-multilingual-cased, stratified 5-fold cross-validation, 4 epochs per fold.
Hyper-parameters are fixed in advance (no tuning on test data).

Usage: python src/train_bert.py --lang en|ur|es
On a GPU (e.g. free Google Colab) add --full to train English on the whole training split.
"""
import argparse
import json, math
import random
import time

import numpy as np
import pandas as pd
import torch
from sklearn.model_selection import StratifiedKFold
from torch.utils.data import DataLoader
from transformers import AutoModelForSequenceClassification, AutoTokenizer, get_linear_schedule_with_warmup

import data
import metrics

CFG = {
    # English: effective batch 16 as two accumulated micro-batches of 8 (same update rule, half the memory)
    "en": dict(model="bert-base-uncased", epochs=1, lr=2e-5, max_len=256, bs=8, accum=2, train_subset=12000),
    "ur": dict(model="bert-base-multilingual-cased", epochs=4, lr=3e-5, max_len=256, bs=16),
    "es": dict(model="bert-base-multilingual-cased", epochs=4, lr=3e-5, max_len=256, bs=16),
    # Spanish-specific BERT (BETO, Canete et al. 2020), chosen in advance as the "better model" try
    "es_beto": dict(model="dccuchile/bert-base-spanish-wwm-cased", epochs=4, lr=3e-5, max_len=256, bs=16),
}
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


def set_seed(s=data.SEED):
    random.seed(s); np.random.seed(s); torch.manual_seed(s)


def batches(tok, texts, labels, max_len, bs, shuffle):
    idx = list(range(len(texts)))
    def collate(ix):
        enc = tok([texts[i] for i in ix], truncation=True, max_length=max_len, padding="max_length", return_tensors="pt")
        enc["labels"] = torch.tensor([labels[i] for i in ix])
        return enc
    return DataLoader(idx, batch_size=bs, shuffle=shuffle, collate_fn=collate)


def train_and_predict(cfg, tr_texts, tr_labels, te_texts, te_labels, tag):
    set_seed()
    tok = AutoTokenizer.from_pretrained(cfg["model"])
    model = AutoModelForSequenceClassification.from_pretrained(cfg["model"], num_labels=2).to(DEVICE)
    dl = batches(tok, tr_texts, tr_labels, cfg["max_len"], cfg["bs"], True)
    accum = cfg.get("accum", 1)
    steps = math.ceil(len(dl) / accum) * cfg["epochs"]
    opt = torch.optim.AdamW(model.parameters(), lr=cfg["lr"], weight_decay=0.01)
    sch = get_linear_schedule_with_warmup(opt, int(0.1 * steps), steps)
    t0, step = time.time(), 0
    model.train()
    for ep in range(cfg["epochs"]):
        for i, b in enumerate(dl):
            b = {k: v.to(DEVICE) for k, v in b.items()}
            loss = model(**b).loss
            (loss / accum).backward()
            if (i + 1) % accum != 0 and (i + 1) != len(dl):
                continue
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step(); sch.step(); opt.zero_grad(); step += 1
            if step % 25 == 0 or step == steps:
                print(f"[{tag}] epoch {ep+1} step {step}/{steps} loss {loss.item():.4f} "
                      f"elapsed {(time.time()-t0)/60:.1f} min", flush=True)
    train_min = (time.time() - t0) / 60
    model.eval(); probs = []
    with torch.no_grad():
        for b in batches(tok, te_texts, te_labels, cfg["max_len"], 32, False):
            b = {k: v.to(DEVICE) for k, v in b.items() if k != "labels"}
            probs += torch.softmax(model(**b).logits, -1)[:, 1].cpu().tolist()
    probs = np.array(probs)
    return probs, train_min, model, tok


def train_and_predict_resumable(cfg, tr_texts, tr_labels, te_texts, te_labels, tag, ckpt_dir):
    """Same training as train_and_predict, but the run can be interrupted and resumed.

    The training order is an explicit seeded permutation per epoch, and a checkpoint (model,
    optimiser, scheduler, random-number states, position, elapsed time) is written every 50
    updates. Resuming from a checkpoint continues exactly where the run stopped. Test
    predictions are also saved in chunks. Used for English, whose CPU run takes about 90 minutes.
    """
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    ck = ckpt_dir / "train_state.pt"
    set_seed()
    tok = AutoTokenizer.from_pretrained(cfg["model"])
    model = AutoModelForSequenceClassification.from_pretrained(cfg["model"], num_labels=2).to(DEVICE)
    bs, accum, n = cfg["bs"], cfg.get("accum", 1), len(tr_texts)
    nb = math.ceil(n / bs)
    steps = math.ceil(nb / accum) * cfg["epochs"]
    opt = torch.optim.AdamW(model.parameters(), lr=cfg["lr"], weight_decay=0.01)
    sch = get_linear_schedule_with_warmup(opt, int(0.1 * steps), steps)
    ep0, i0, step, elapsed = 0, 0, 0, 0.0
    if ck.exists():
        st = torch.load(ck, weights_only=False)
        model.load_state_dict(st["model"]); opt.load_state_dict(st["opt"]); sch.load_state_dict(st["sch"])
        ep0, i0, step, elapsed = st["ep"], st["i"], st["step"], st["elapsed"]
        torch.set_rng_state(st["torch_rng"]); random.setstate(st["py_rng"]); np.random.set_state(st["np_rng"])
        print(f"[{tag}] resumed at update {step}/{steps}", flush=True)
        del st
    def collate(ix):
        enc = tok([tr_texts[j] for j in ix], truncation=True, max_length=cfg["max_len"], padding="max_length", return_tensors="pt")
        enc["labels"] = torch.tensor([tr_labels[j] for j in ix])
        return enc
    t0 = time.time()
    model.train()
    if step < steps:
        for ep in range(ep0, cfg["epochs"]):
            order = torch.randperm(n, generator=torch.Generator().manual_seed(data.SEED * 1000 + ep)).tolist()
            for i in range(i0 if ep == ep0 else 0, nb):
                b = {k: v.to(DEVICE) for k, v in collate(order[i * bs:(i + 1) * bs]).items()}
                loss = model(**b).loss
                (loss / accum).backward()
                if (i + 1) % accum != 0 and (i + 1) != nb:
                    continue
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step(); sch.step(); opt.zero_grad(); step += 1
                if step % 25 == 0 or step == steps:
                    print(f"[{tag}] epoch {ep+1} step {step}/{steps} loss {loss.item():.4f} "
                          f"elapsed {elapsed + (time.time()-t0)/60:.1f} min", flush=True)
                if step % 50 == 0 or step == steps:
                    nxt_ep, nxt_i = (ep, i + 1) if i + 1 < nb else (ep + 1, 0)
                    tmp = ck.with_suffix(".tmp")
                    torch.save({"model": model.state_dict(), "opt": opt.state_dict(), "sch": sch.state_dict(),
                                "ep": nxt_ep, "i": nxt_i, "step": step, "elapsed": elapsed + (time.time() - t0) / 60,
                                "torch_rng": torch.get_rng_state(), "py_rng": random.getstate(), "np_rng": np.random.get_state()}, tmp)
                    tmp.replace(ck)
        train_min = elapsed + (time.time() - t0) / 60
    else:
        train_min = elapsed
    (ckpt_dir / "train_minutes.txt").write_text(f"{train_min:.2f}")
    train_min = float((ckpt_dir / "train_minutes.txt").read_text())
    model.eval()
    chunk = 640
    with torch.no_grad():
        for c0 in range(0, len(te_texts), chunk):
            f = ckpt_dir / f"probs_{c0:06d}.json"
            if f.exists():
                continue
            pr = []
            for b in batches(tok, te_texts[c0:c0 + chunk], te_labels[c0:c0 + chunk], cfg["max_len"], 32, False):
                b = {k: v.to(DEVICE) for k, v in b.items() if k != "labels"}
                pr += torch.softmax(model(**b).logits, -1)[:, 1].cpu().tolist()
            f.write_text(json.dumps(pr))
            print(f"[{tag}] predicted {min(c0 + chunk, len(te_texts))}/{len(te_texts)} test articles", flush=True)
    probs = []
    for c0 in range(0, len(te_texts), chunk):
        probs += json.loads((ckpt_dir / f"probs_{c0:06d}.json").read_text())
    return np.array(probs), train_min, model, tok


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--lang", required=True, choices=["en", "ur", "es", "es_beto"])
    ap.add_argument("--full", action="store_true", help="English: use the whole training split")
    ap.add_argument("--save", action="store_true", help="save the fine-tuned model to models/")
    ap.add_argument("--resume", action="store_true", help="Spanish: reuse folds finished by an interrupted earlier run")
    a = ap.parse_args()
    cfg = dict(CFG[a.lang]); torch.set_num_threads(max(1, torch.get_num_threads()))
    out = {"config": cfg, "device": DEVICE}

    if a.lang in ("en", "ur"):
        if a.lang == "en":
            train, _, test = data.split_english(data.load_english())
            train = train.rename(columns={"text_clean": "text"}); test = test.rename(columns={"text_clean": "text"})
            if not a.full:
                train = train.sample(n=cfg["train_subset"], random_state=data.SEED)
            else:
                cfg["train_subset"] = None
            train, test = train[["text", "label"]].copy(), test[["text", "label"]].copy()
            import gc; gc.collect()
        else:
            train, test = data.load_urdu()
        if a.lang == "en":   # long CPU run: resumable (add --resume to continue an interrupted run)
            ck_dir = metrics.RESULTS / "cache" / "bert_en_run"
            if not a.resume and ck_dir.exists():
                import shutil; shutil.rmtree(ck_dir)
            probs, mins, model, tok = train_and_predict_resumable(cfg, train.text.tolist(), train.label.tolist(),
                                                                  test.text.tolist(), test.label.tolist(), a.lang,
                                                                  metrics.RESULTS / "cache" / "bert_en_run")
        else:
            probs, mins, model, tok = train_and_predict(cfg, train.text.tolist(), train.label.tolist(),
                                                        test.text.tolist(), test.label.tolist(), a.lang)
        pred = (probs >= 0.5).astype(int)
        out.update(n_train=len(train), train_minutes=round(mins, 1), test=metrics.compute(test.label, pred, probs))
        pd.DataFrame({"label": test.label, "prob_fake": probs}).to_csv(metrics.RESULTS / f"bert_{a.lang}_test_predictions.csv", index=False)
        if a.save:
            dest = metrics.RESULTS.parent / "models" / f"bert_{a.lang}"
            model.save_pretrained(dest); tok.save_pretrained(dest)
    else:
        d = data.load_spanish()
        skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=data.SEED)
        folds = []
        cache = metrics.RESULTS / "cache"; cache.mkdir(parents=True, exist_ok=True)
        for k, (tr, te) in enumerate(skf.split(d.text, d.label)):
            done = cache / f"bert_{a.lang}_fold{k+1}.json"
            if a.resume and done.exists():   # resume: a fold already finished in an earlier (interrupted) run
                folds.append(json.loads(done.read_text())); print("fold", k + 1, "loaded from cache", flush=True)
                continue
            probs, mins, _, _ = train_and_predict(cfg, d.text.iloc[tr].tolist(), d.label.iloc[tr].tolist(),
                                                  d.text.iloc[te].tolist(), d.label.iloc[te].tolist(), f"{a.lang} fold {k+1}")
            m = metrics.compute(d.label.iloc[te], (probs >= 0.5).astype(int), probs); m["train_minutes"] = round(mins, 1)
            folds.append(m); print(m, flush=True)
            done.write_text(json.dumps(m, indent=1))
        out.update(n=len(d), folds=folds, cv_summary=metrics.summarize_folds(folds))
    metrics.save(f"bert_{a.lang}", out)
    print(out)


if __name__ == "__main__":
    main()
