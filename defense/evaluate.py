"""Evaluation of the public and fine-tuned checkpoints on the held-out test partition (RQ3).

    python -m defense.evaluate --detector roberta --dataset ISOT
    python -m defense.evaluate --summary
"""
from __future__ import annotations

import argparse
import glob
import os
from typing import Optional

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score
from transformers import AutoConfig, AutoModelForSequenceClassification, AutoTokenizer

from defense.finetune import (
    CHECKPOINT_DIR, CORPUS_DIR, SPECS, DetectorSpec, nli_pairs, resolve_entailment_id, resolve_label2id,
)

EVAL_DIR = os.path.join("outputs", "RQ3", "fine_tuning", "evaluation")
MODELS = ("original", "hardened_targeted")


@torch.inference_mode()
def predict_labels(model, tokenizer, spec: DetectorSpec, titles, texts,
                   device: str, batch_size: int = 16,
                   entail_id: Optional[int] = None) -> np.ndarray:
    """Predicted class id per row.

    For NLI detectors the prediction is the argmax over the entailment logits of
    the two hypotheses, i.e. the decision rule of the zero-shot pipeline.
    """
    model = model.to(device).eval()
    preds = []
    n = len(titles)
    for start in range(0, n, batch_size):
        bt = titles[start:start + batch_size]
        bx = texts[start:start + batch_size]

        if spec.nli_mode:
            premises = [spec.input_fn(t, x) for t, x in zip(bt, bx)]
            flat_prem, flat_hyp = [], []
            for prem in premises:
                for pair in nli_pairs(prem, spec):
                    flat_prem.append(pair[0])
                    flat_hyp.append(pair[1])
            enc = tokenizer(flat_prem, flat_hyp, truncation="only_first",
                            padding="max_length", max_length=spec.max_len,
                            return_tensors="pt")
            enc = {k: v.to(device) for k, v in enc.items()}
            logits = model(**enc).logits
            entail = logits.view(len(premises), len(spec.candidate_labels), -1)[..., entail_id]
            preds.append(torch.argmax(entail, dim=-1).cpu().numpy())
            continue

        strs = [spec.input_fn(t, x) for t, x in zip(bt, bx)]
        enc = tokenizer(strs, truncation=True, padding="max_length", max_length=spec.max_len,
                        return_tensors="pt")
        enc = {k: v.to(device) for k, v in enc.items()}
        if spec.needs_global_attention:
            gam = torch.zeros_like(enc["input_ids"])
            gam[:, 0] = 1
            enc["global_attention_mask"] = gam
        logits = model(**enc).logits
        preds.append(torch.argmax(F.softmax(logits, dim=-1), dim=-1).cpu().numpy())
    return np.concatenate(preds) if preds else np.array([], dtype=int)


def predict(detector: str, dataset: str, corpus_dir: str, ckpt_root: str, out_dir: str,
            batch_size: int) -> str:
    spec = SPECS[detector]
    test = pd.read_parquet(os.path.join(corpus_dir, f"{detector}_{dataset}.parquet"))
    test = test[test["split"] == "test"].reset_index(drop=True)
    titles = test["title"].fillna("").tolist()
    texts = test["text"].fillna("").tolist()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    config = AutoConfig.from_pretrained(spec.base_model)
    if spec.nli_mode:
        entail_id = resolve_entailment_id(config)
        gold2id = {lbl: i for i, lbl in enumerate(spec.candidate_labels)}
    else:
        entail_id = None
        gold2id = resolve_label2id(spec, config)
    print(f"[eval] {detector} @ {dataset} | test rows={len(test)}")

    hardened = os.path.join(ckpt_root, f"{detector}_{dataset}_targeted")
    if not os.path.isdir(hardened):
        raise SystemExit(f"fine-tuned checkpoint not found: {hardened} (run python -m defense.finetune first)")

    out = test[["ID", "label", "is_adversarial", "evaded"]].copy()
    for tag, path in zip(MODELS, (spec.base_model, hardened)):
        tokenizer = AutoTokenizer.from_pretrained(path)
        model = AutoModelForSequenceClassification.from_pretrained(path)
        pred = predict_labels(model, tokenizer, spec, titles, texts, device, batch_size, entail_id)
        out[f"pred_fake__{tag}"] = (pred == gold2id["FAKE"]).astype(int)
        del model
        if device == "cuda":
            torch.cuda.empty_cache()

    os.makedirs(out_dir, exist_ok=True)
    path = os.path.join(out_dir, f"{detector}_{dataset}_predictions.csv")
    out.to_csv(path, index=False)
    print(f"[eval] predictions -> {path}")
    return path


def summarize(eval_dir: str) -> pd.DataFrame:
    """Precision, recall and F1 on the FAKE class, accuracy and macro-F1, per detector and model."""
    rows = []
    for path in sorted(glob.glob(os.path.join(eval_dir, "*_predictions.csv"))):
        detector, dataset = os.path.basename(path)[: -len("_predictions.csv")].rsplit("_", 1)
        df = pd.read_csv(path)
        y = (df["label"] == "FAKE").astype(int)
        for tag in MODELS:
            yp = df[f"pred_fake__{tag}"]
            rows.append({
                "detector": detector, "dataset": dataset,
                "model": "base" if tag == "original" else "on_target", "n": len(df),
                "precision_fake": precision_score(y, yp, zero_division=0),
                "recall_fake": recall_score(y, yp, zero_division=0),
                "f1_fake": f1_score(y, yp, zero_division=0),
                "accuracy": accuracy_score(y, yp),
                "macro_f1": f1_score(y, yp, average="macro"),
            })
    table = pd.DataFrame(rows)
    out_path = os.path.join(eval_dir, "finetuning_results.csv")
    table.round(4).to_csv(out_path, index=False)
    print(table.round(4).to_string(index=False))
    print(f"[eval] table -> {out_path}")
    return table


def main() -> int:
    p = argparse.ArgumentParser(description="Evaluate base vs fine-tuned detectors (RQ3).")
    p.add_argument("--detector", choices=list(SPECS))
    p.add_argument("--dataset", choices=["ATN", "ISOT"])
    p.add_argument("--summary", action="store_true", help="Only rebuild the results table from the predictions.")
    p.add_argument("--corpus-dir", default=CORPUS_DIR)
    p.add_argument("--ckpt-root", default=CHECKPOINT_DIR)
    p.add_argument("--out-dir", default=EVAL_DIR)
    p.add_argument("--batch-size", type=int, default=16)
    a = p.parse_args()
    if not a.summary:
        if not (a.detector and a.dataset):
            p.error("--detector and --dataset are required unless --summary is given")
        predict(a.detector, a.dataset, a.corpus_dir, a.ckpt_root, a.out_dir, a.batch_size)
    summarize(a.out_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
