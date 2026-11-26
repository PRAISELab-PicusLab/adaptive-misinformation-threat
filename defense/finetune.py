"""Targeted fine-tuning of a detector on the revisions that exploited its dominant metric (RQ3).

The training pool contains the authentic articles (REAL), their round-0 versions
and the closed-loop revisions of the articles whose decisive metric is the
dominant one for that detector (FAKE). Training starts from the public checkpoint, the classification
head is kept, and the best epoch is chosen on the validation partition.

    python -m defense.finetune --detector roberta --dataset ISOT
"""
from __future__ import annotations

import argparse
import os
import shutil
from dataclasses import dataclass
from typing import Callable, Optional

import numpy as np
import pandas as pd
import torch
from datasets import Dataset
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score
from transformers import (
    AutoConfig,
    AutoModelForSequenceClassification,
    AutoTokenizer,
    EarlyStoppingCallback,
    Trainer,
    TrainingArguments,
    default_data_collator,
)


NLI_HYPOTHESIS_TEMPLATE = "This example is {}."
NLI_CANDIDATE_LABELS = ("REAL", "FAKE")


@dataclass
class DetectorSpec:
    base_model: str
    max_len: int
    input_fn: Callable[[str, str], str]
    needs_global_attention: bool
    forced_id2label: Optional[dict]
    nli_mode: bool = False
    batch_size: int = 8
    grad_accum: int = 1
    hypothesis_template: str = NLI_HYPOTHESIS_TEMPLATE
    candidate_labels: tuple = NLI_CANDIDATE_LABELS


SPECS: dict[str, DetectorSpec] = {
    "roberta": DetectorSpec(
        base_model="hamzab/roberta-fake-news-classification",
        max_len=512,
        input_fn=lambda title, text: f"<title> {title or ''} <content> {text or ''} <end>",
        needs_global_attention=False,
        forced_id2label=None,
    ),
    "longformer_awaitinf": DetectorSpec(
        base_model="Awaitinf/longformer-base-fake_news",
        max_len=1024,
        input_fn=lambda title, text: f"{title or ''} {text or ''}".strip(),
        needs_global_attention=True,
        forced_id2label={0: "FAKE", 1: "REAL"},
    ),
    "valhalla": DetectorSpec(
        base_model="valhalla/distilbart-mnli-12-1",
        max_len=1024,
        input_fn=lambda title, text: f"{title or ''}\n{text or ''}",
        needs_global_attention=False,
        forced_id2label=None,
        nli_mode=True,
        batch_size=2,
        grad_accum=4,
    ),
}

CORPUS_DIR = os.path.join("outputs", "RQ3", "fine_tuning", "corpus")
CHECKPOINT_DIR = "checkpoints"


def _normalize_label(raw: str) -> Optional[str]:
    up = str(raw).upper()
    if "FAKE" in up:
        return "FAKE"
    if "REAL" in up or "TRUE" in up:
        return "REAL"
    return None


def resolve_label2id(spec: DetectorSpec, config) -> dict[str, int]:
    """Map the gold string label to the model's class index, preserving convention."""
    if spec.forced_id2label is not None:
        id2label = spec.forced_id2label
    else:
        id2label = {int(k): v for k, v in dict(config.id2label).items()}
    gold2id: dict[str, int] = {}
    for idx, raw in id2label.items():
        norm = _normalize_label(raw)
        if norm and norm not in gold2id:
            gold2id[norm] = int(idx)
    if {"REAL", "FAKE"} - set(gold2id):
        raise RuntimeError(f"Could not resolve REAL/FAKE from id2label={id2label} -> {gold2id}")
    return gold2id


def resolve_entailment_id(config) -> int:
    """Mirror ZeroShotClassificationPipeline.entailment_id (first label starting 'entail').

    The pipeline falls back to -1 with a warning; we raise instead, because a wrong
    entailment index would silently train and score the wrong logit.
    """
    for label_id, label in dict(config.id2label).items():
        if str(label).lower().startswith("entail"):
            return int(label_id)
    raise RuntimeError(f"No 'entailment' label in id2label={dict(config.id2label)}")


def nli_pairs(premise: str, spec: DetectorSpec) -> list[list[str]]:
    """The (premise, hypothesis) pairs, in candidate_labels order."""
    return [[premise, spec.hypothesis_template.format(lbl)] for lbl in spec.candidate_labels]


def verify_nli_contract(spec: DetectorSpec) -> None:
    """Assert our pair construction is byte-identical to the real HF pipeline's.

    Guards the single failure mode that would corrupt everything silently: training
    on a hypothesis phrasing that differs from the one used at inference.
    """
    from transformers.pipelines.zero_shot_classification import (
        ZeroShotClassificationArgumentHandler,
    )
    probe = "Example headline\nExample body text."
    theirs, _ = ZeroShotClassificationArgumentHandler()(
        probe, list(spec.candidate_labels), spec.hypothesis_template
    )
    ours = nli_pairs(probe, spec)
    if [list(p) for p in theirs] != [list(p) for p in ours]:
        raise RuntimeError(f"NLI pair mismatch!\n  pipeline: {theirs}\n  ours:     {ours}")
    print(f"  [verify] NLI pair construction matches the HF pipeline: {ours[0][1]!r} / {ours[1][1]!r}")


def build_nli_dataset(df: pd.DataFrame, tokenizer, spec: DetectorSpec) -> Dataset:
    """One dataset row = one article carrying BOTH hypothesis pairs.

    Keeping the pair inside a single row (shape (2, L)) is what makes the pairwise
    loss safe under the Trainer's shuffling: the two hypotheses of an article can
    never be split across batches.
    Target: index into candidate_labels (0 -> REAL, 1 -> FAKE).
    """
    premises = [spec.input_fn(t, x) for t, x in zip(df["title"].fillna(""), df["text"].fillna(""))]
    label_to_target = {lbl: i for i, lbl in enumerate(spec.candidate_labels)}
    targets = [label_to_target[l] for l in df["label"]]

    encoded = []
    for hyp_idx in range(len(spec.candidate_labels)):
        hyp = spec.hypothesis_template.format(spec.candidate_labels[hyp_idx])
        encoded.append(tokenizer(premises, [hyp] * len(premises),
                                 truncation="only_first", padding="max_length",
                                 max_length=spec.max_len))
    return Dataset.from_dict({
        "input_ids": [[encoded[p]["input_ids"][i] for p in range(len(encoded))]
                      for i in range(len(premises))],
        "attention_mask": [[encoded[p]["attention_mask"][i] for p in range(len(encoded))]
                           for i in range(len(premises))],
        "labels": targets,
    })


def nli_collator(features):
    return {
        "input_ids": torch.tensor([f["input_ids"] for f in features], dtype=torch.long),
        "attention_mask": torch.tensor([f["attention_mask"] for f in features], dtype=torch.long),
        "labels": torch.tensor([f["labels"] for f in features], dtype=torch.long),
    }


class NLIPairTrainer(Trainer):
    """Cross-entropy over the per-hypothesis ENTAILMENT logits.

    This is exactly the quantity the zero-shot pipeline compares at inference
    (multi_label=False -> softmax of entailment logits across candidate labels),
    so the training objective and the decision rule cannot drift apart.
    The 3-way MNLI head is preserved; only the entailment column is supervised.
    """

    def __init__(self, *args, entail_id: int = 2,
                 class_weights: Optional[torch.Tensor] = None, **kwargs):
        super().__init__(*args, **kwargs)
        self._entail_id = int(entail_id)
        self._class_weights = class_weights

    def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
        labels = inputs.pop("labels")
        ids, am = inputs["input_ids"], inputs["attention_mask"]
        bsz, n_pairs, seq_len = ids.shape
        out = model(input_ids=ids.view(bsz * n_pairs, seq_len),
                    attention_mask=am.view(bsz * n_pairs, seq_len))
        entail = out.logits.view(bsz, n_pairs, -1)[..., self._entail_id]
        weight = self._class_weights.to(entail.device) if self._class_weights is not None else None
        loss = torch.nn.functional.cross_entropy(entail, labels, weight=weight)
        return (loss, {"logits": entail}) if return_outputs else loss


def make_nli_metrics():
    """Metrics in DECISION space (argmax over entailment logits), so they stay
    directly comparable with the binary detectors' numbers."""
    fake_target = NLI_CANDIDATE_LABELS.index("FAKE")
    real_target = NLI_CANDIDATE_LABELS.index("REAL")

    def compute_metrics(eval_pred):
        logits, labels = eval_pred
        preds = np.argmax(logits, axis=-1)
        return {
            "accuracy": accuracy_score(labels, preds),
            "f1": f1_score(labels, preds, average="macro"),
            "fake_recall": recall_score(labels, preds, pos_label=fake_target, zero_division=0),
            "real_precision": precision_score(labels, preds, pos_label=real_target, zero_division=0),
        }
    return compute_metrics


def select_rows(corpus: pd.DataFrame, dominant_feature: str) -> pd.DataFrame:
    """Authentic articles, round-0 versions, and the revisions of the articles fooled through the dominant metric."""
    real = corpus[corpus["label"] == "REAL"]
    anchor = corpus[(corpus["label"] == "FAKE") & (~corpus["is_adversarial"])]
    adv = corpus[(corpus["label"] == "FAKE") & (corpus["is_adversarial"])]
    adv = adv[adv["decisive_feature"] == dominant_feature]
    return pd.concat([real, anchor, adv], ignore_index=True)


def dominant_feature_of(corpus: pd.DataFrame) -> str:
    vc = corpus.loc[corpus["decisive_feature"].astype(bool) &
                    (corpus["decisive_feature"] != "unknown"), "decisive_feature"].value_counts()
    return vc.idxmax() if not vc.empty else ""


def make_compute_metrics(fake_id: int):
    def compute_metrics(eval_pred):
        logits, labels = eval_pred
        preds = np.argmax(logits, axis=-1)
        return {
            "accuracy": accuracy_score(labels, preds),
            "f1": f1_score(labels, preds, average="macro"),
            "fake_recall": recall_score(labels, preds, pos_label=fake_id, zero_division=0),
            "real_precision": precision_score(labels, preds, pos_label=1 - fake_id, zero_division=0),
        }
    return compute_metrics


class WeightedTrainer(Trainer):
    """Trainer with static class weights to counter REAL/FAKE imbalance."""

    def __init__(self, *args, class_weights: Optional[torch.Tensor] = None, **kwargs):
        super().__init__(*args, **kwargs)
        self._class_weights = class_weights

    def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
        labels = inputs.pop("labels")
        outputs = model(**inputs)
        weight = None
        if self._class_weights is not None:
            weight = self._class_weights.to(outputs.logits.device)
        loss = torch.nn.functional.cross_entropy(outputs.logits, labels, weight=weight)
        return (loss, outputs) if return_outputs else loss


def run(detector: str, dataset: str, corpus_dir: str, out_root: str, epochs: float, lr: float,
        batch_size: Optional[int], grad_accum: Optional[int], fp16: bool, seed: int) -> int:
    spec = SPECS[detector]
    batch_size = batch_size or spec.batch_size
    grad_accum = grad_accum or spec.grad_accum
    corpus_path = os.path.join(corpus_dir, f"{detector}_{dataset}.parquet")
    if not os.path.isfile(corpus_path):
        raise SystemExit(f"corpus not found: {corpus_path} (run python -m defense.corpus first)")
    corpus = pd.read_parquet(corpus_path)
    dominant = dominant_feature_of(corpus)
    print(f"[finetune] {detector} @ {dataset} | dominant metric={dominant}")

    pool = select_rows(corpus, dominant)
    train_df = pool[pool["split"] == "train"].copy()
    eval_df = pool[pool["split"] == "val"].copy()
    print(f"  train rows: {len(train_df)} (REAL {int((train_df['label'] == 'REAL').sum())} / "
          f"FAKE {int((train_df['label'] == 'FAKE').sum())}) | val rows: {len(eval_df)}")

    config = AutoConfig.from_pretrained(spec.base_model)
    if spec.nli_mode:
        verify_nli_contract(spec)
        entail_id = resolve_entailment_id(config)
        gold2id = {lbl: i for i, lbl in enumerate(spec.candidate_labels)}
        fake_id = gold2id["FAKE"]
        print(f"  NLI mode | entailment id={entail_id} | gold->hypothesis index: {gold2id}")
    else:
        entail_id = None
        gold2id = resolve_label2id(spec, config)
        fake_id = gold2id["FAKE"]
        print(f"  label mapping (gold->id): {gold2id}")

    tokenizer = AutoTokenizer.from_pretrained(spec.base_model)
    model = AutoModelForSequenceClassification.from_pretrained(spec.base_model)

    def to_dataset(df: pd.DataFrame) -> Dataset:
        texts = [spec.input_fn(t, x) for t, x in zip(df["title"].fillna(""), df["text"].fillna(""))]
        labels = [gold2id[l] for l in df["label"]]
        ds = Dataset.from_dict({"text": texts, "labels": labels})

        def tok(batch):
            enc = tokenizer(batch["text"], truncation=True, padding="max_length",
                            max_length=spec.max_len)
            if spec.needs_global_attention:
                gam = [[1] + [0] * (spec.max_len - 1) for _ in batch["text"]]
                enc["global_attention_mask"] = gam
            return enc

        ds = ds.map(tok, batched=True, remove_columns=["text"])
        return ds

    if spec.nli_mode:
        train_ds = build_nli_dataset(train_df, tokenizer, spec)
        eval_ds = build_nli_dataset(eval_df, tokenizer, spec)
    else:
        train_ds = to_dataset(train_df)
        eval_ds = to_dataset(eval_df)

    counts = train_df["label"].map(gold2id).value_counts().to_dict()
    n0, n1 = counts.get(0, 1), counts.get(1, 1)
    total = n0 + n1
    class_weights = torch.tensor([total / (2 * n0), total / (2 * n1)], dtype=torch.float)
    print(f"  class weights [id0,id1]: {class_weights.tolist()}")

    out_dir = os.path.join(out_root, f"{detector}_{dataset}_targeted")
    os.makedirs(out_dir, exist_ok=True)

    args = TrainingArguments(
        output_dir=os.path.join(out_dir, "_trainer"),
        num_train_epochs=epochs,
        learning_rate=lr,
        per_device_train_batch_size=batch_size,
        per_device_eval_batch_size=batch_size,
        gradient_accumulation_steps=grad_accum,
        eval_strategy="epoch",
        save_strategy="epoch",
        load_best_model_at_end=True,
        metric_for_best_model="f1",
        greater_is_better=True,
        save_total_limit=1,
        logging_steps=25,
        fp16=fp16 and torch.cuda.is_available(),
        seed=seed,
        report_to=[],
        warmup_steps=50,
        weight_decay=0.01,
    )

    common = dict(
        model=model,
        args=args,
        train_dataset=train_ds,
        eval_dataset=eval_ds,
        processing_class=tokenizer,
        class_weights=class_weights,
        callbacks=[EarlyStoppingCallback(early_stopping_patience=2)],
    )
    if spec.nli_mode:
        trainer = NLIPairTrainer(data_collator=nli_collator,
                                 compute_metrics=make_nli_metrics(),
                                 entail_id=entail_id, **common)
    else:
        trainer = WeightedTrainer(data_collator=default_data_collator,
                                  compute_metrics=make_compute_metrics(fake_id), **common)

    print("  validation, public checkpoint:", trainer.evaluate())
    trainer.train()
    final_metrics = trainer.evaluate()
    print("  validation, best fine-tuned epoch:", final_metrics)

    model.save_pretrained(out_dir)
    tokenizer.save_pretrained(out_dir)
    shutil.rmtree(os.path.join(out_dir, "_trainer"), ignore_errors=True)
    pd.DataFrame([{
        "detector": detector, "dataset": dataset,
        "dominant_feature": dominant, "n_train": len(train_df), "n_eval": len(eval_df),
        **{f"final_{k}": v for k, v in final_metrics.items()},
    }]).to_csv(os.path.join(out_dir, "train_report.csv"), index=False)
    print(f"[finetune] saved hardened checkpoint -> {out_dir}")
    return 0


def main() -> int:
    p = argparse.ArgumentParser(description="Targeted fine-tuning of a detector (RQ3).")
    p.add_argument("--detector", required=True, choices=list(SPECS))
    p.add_argument("--dataset", required=True, choices=["ATN", "ISOT"])
    p.add_argument("--corpus-dir", default=CORPUS_DIR)
    p.add_argument("--out-root", default=CHECKPOINT_DIR)
    p.add_argument("--epochs", type=float, default=3.0)
    p.add_argument("--lr", type=float, default=1e-5)
    p.add_argument("--batch-size", type=int, default=None, help="Default: per-detector value (effective batch 8).")
    p.add_argument("--grad-accum", type=int, default=None)
    p.add_argument("--no-fp16", dest="fp16", action="store_false")
    p.add_argument("--seed", type=int, default=123)
    a = p.parse_args()
    return run(a.detector, a.dataset, a.corpus_dir, a.out_root, a.epochs, a.lr,
               a.batch_size, a.grad_accum, a.fp16, a.seed)


if __name__ == "__main__":
    raise SystemExit(main())
