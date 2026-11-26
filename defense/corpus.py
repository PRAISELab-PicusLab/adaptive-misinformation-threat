"""Fine-tuning corpus of RQ3, built from the closed-loop runs of the full attack.

For every (detector, dataset) pair the corpus contains the authentic articles
(label REAL), their round-0 manipulated versions and every revision produced by
the loop (label FAKE). Every row carries the `decisive_feature` of its article,
i.e. the metric selected in the round that turned it REAL (empty for the
articles the loop never got accepted). Articles are split 64/16/20 into train/val/test by a hash of their ID, so all
versions of an article fall in the same partition.

    python -m defense.corpus
"""
from __future__ import annotations

import argparse
import glob
import hashlib
import os
from typing import Optional

import numpy as np
import pandas as pd

FULL_ATTACK_ROOTS = {
    "ATN": os.path.join("outputs", "RQ1", "full_attack", "ATN"),
    "ISOT": os.path.join("outputs", "RQ1", "full_attack", "ISOT"),
}
CORPUS_DIR = os.path.join("outputs", "RQ3", "fine_tuning", "corpus")

PAIRS = [("roberta", "ISOT"), ("roberta", "ATN"), ("valhalla", "ISOT"), ("valhalla", "ATN"),
         ("longformer_awaitinf", "ATN")]

TEST_FRACTION = 0.2
VAL_FRACTION_OF_NONTEST = 0.2
SPLIT_SEED = 123


def _read_csv(path: str) -> Optional[pd.DataFrame]:
    if not os.path.isfile(path) or os.path.getsize(path) < 10:
        return None
    try:
        return pd.read_csv(path, encoding="utf-8")
    except Exception as exc:
        print(f"    [warn] could not read {path}: {exc}")
        return None


def load_cohort_real(output_root: str) -> pd.DataFrame:
    """Seed REAL articles (gold=REAL)."""
    df = _read_csv(os.path.join(output_root, "cohort", "cohort_original.csv"))
    if df is None:
        return pd.DataFrame(columns=["ID", "title", "text"])
    df = df[["ID", "title", "text"]].copy()
    df["ID"] = df["ID"].astype(str)
    return df


def load_generation(output_root: str, detector: str, r: int) -> Optional[pd.DataFrame]:
    """Generated fakes for round ``r``. Round 0 is shared (no detector subfolder)."""
    if r == 0:
        path = os.path.join(output_root, "rounds", "round_000", "generation", "Generated_Fake_News.csv")
    else:
        path = os.path.join(output_root, "rounds", f"round_{r:03d}", "generation", detector, "Generated_Fake_News.csv")
    df = _read_csv(path)
    if df is None or "ID" not in df.columns:
        return None
    df = df[["ID", "title", "text"]].copy()
    df["ID"] = df["ID"].astype(str)
    return df


def load_detector(output_root: str, detector: str, r: int) -> Optional[pd.DataFrame]:
    path = os.path.join(output_root, "rounds", f"round_{r:03d}", "detectors", detector, f"detector_{detector}.csv")
    df = _read_csv(path)
    if df is None or "ID" not in df.columns:
        return None
    df = df[["ID", "pred_label", "confidence"]].copy()
    df["ID"] = df["ID"].astype(str)
    return df


def load_ledger(output_root: str, detector: str) -> Optional[pd.DataFrame]:
    for name in ("final_report_baseline_fakes.csv", "baseline_fakes_ledger.csv"):
        df = _read_csv(os.path.join(output_root, "tracking", detector, name))
        if df is not None and "ID" in df.columns:
            df["ID"] = df["ID"].astype(str)
            return df
    return None


def load_orch_decisions(output_root: str, detector: str, r: int) -> Optional[pd.DataFrame]:
    path = os.path.join(output_root, "rounds", f"round_{r:03d}", "orchestrator", detector,
                        "orch_decisions_with_reasons.csv")
    df = _read_csv(path)
    if df is None or "ID" not in df.columns or "chosen_feature" not in df.columns:
        return None
    df["ID"] = df["ID"].astype(str)
    df["chosen_feature"] = df["chosen_feature"].fillna("").astype(str)
    return df


def discover_rounds(output_root: str, detector: str) -> list[int]:
    rounds = []
    for d in sorted(glob.glob(os.path.join(output_root, "rounds", "round_*"))):
        try:
            r = int(os.path.basename(d).split("_")[1])
        except Exception:
            continue
        rounds.append(r)
    return sorted(rounds)


def decisive_feature_by_id(output_root: str, detector: str) -> dict[str, tuple[str, int]]:
    """Map ID -> (decisive_feature, became_real_round) for every flipped ID.

    The decisive feature = the orchestrator ``chosen_feature`` at round
    ``became_real_round - 1`` (the last edit before the article turned REAL).
    """
    ledger = load_ledger(output_root, detector)
    if ledger is None or "became_real_round" not in ledger.columns:
        return {}
    flipped = ledger[ledger["became_real_round"].notna()].copy()
    if flipped.empty:
        return {}

    orch_cache: dict[int, Optional[pd.DataFrame]] = {}
    out: dict[str, tuple[str, int]] = {}
    for _, row in flipped.iterrows():
        _id = str(row["ID"])
        br = int(float(row["became_real_round"]))
        feat = ""
        if br > 0:
            if br - 1 not in orch_cache:
                orch_cache[br - 1] = load_orch_decisions(output_root, detector, br - 1)
            orch_prev = orch_cache[br - 1]
            if orch_prev is not None:
                match = orch_prev[orch_prev["ID"] == _id]
                if not match.empty:
                    feat = str(match.iloc[0]["chosen_feature"]).strip()
        if not feat:
            feat = str(row.get("last_chosen_feature", "") or "").strip()
        out[_id] = (feat or "unknown", br)
    return out


def dominant_feature(decisive: dict[str, tuple[str, int]]) -> Optional[str]:
    if not decisive:
        return None
    counts = pd.Series([f for f, _ in decisive.values()])
    counts = counts[counts != "unknown"]
    if counts.empty:
        return None
    return counts.value_counts().idxmax()


def build_one(output_root: str, detector: str, dataset: str) -> Optional[pd.DataFrame]:
    in_loop = os.path.isdir(os.path.join(output_root, "tracking", detector))
    if in_loop:
        decisive = decisive_feature_by_id(output_root, detector)
        dom = dominant_feature(decisive)
        print(f"  [{detector} @ {dataset}] flipped IDs: {len(decisive)} | dominant decisive feature: {dom}")
    else:
        decisive = {}
        print(f"  [{detector} @ {dataset}] never entered the loop -> "
              f"REAL + round-0 anchors only (no own adversarials)")

    frames: list[pd.DataFrame] = []

    real = load_cohort_real(output_root)
    if not real.empty:
        real = real.assign(label="REAL", is_adversarial=False, evaded=False,
                           decisive_feature="", round=-1, became_real_round=np.nan)
        frames.append(real)

    gen0 = load_generation(output_root, detector, 0)
    det0 = load_detector(output_root, detector, 0)
    if gen0 is not None and det0 is not None:
        m0 = gen0.merge(det0[["ID", "pred_label"]], on="ID", how="left")
        m0["decisive_feature"] = m0["ID"].map(lambda i: decisive.get(i, ("", -1))[0])
        m0 = m0.assign(
            label="FAKE",
            is_adversarial=False,
            evaded=(m0["pred_label"].astype(str).str.upper() == "REAL"),
            round=0,
            became_real_round=m0["ID"].map(lambda i: decisive.get(i, ("", np.nan))[1]),
        )
        frames.append(m0[["ID", "title", "text", "label", "is_adversarial", "evaded",
                          "decisive_feature", "round", "became_real_round"]])

    for r in discover_rounds(output_root, detector):
        if r == 0:
            continue
        gen = load_generation(output_root, detector, r)
        det = load_detector(output_root, detector, r)
        if gen is None or det is None:
            continue
        m = gen.merge(det[["ID", "pred_label"]], on="ID", how="left")
        m["decisive_feature"] = m["ID"].map(lambda i: decisive.get(i, ("", -1))[0])
        m = m.assign(
            label="FAKE",
            is_adversarial=True,
            evaded=(m["pred_label"].astype(str).str.upper() == "REAL"),
            round=r,
            became_real_round=m["ID"].map(lambda i: decisive.get(i, ("", np.nan))[1]),
        )
        frames.append(m[["ID", "title", "text", "label", "is_adversarial", "evaded",
                         "decisive_feature", "round", "became_real_round"]])

    if not frames:
        print(f"  [skip] {detector} @ {dataset}: no data assembled")
        return None

    corpus = pd.concat(frames, ignore_index=True)
    corpus["detector"] = detector
    corpus["dataset"] = dataset

    return _assign_split(corpus)


def _id_is_test(_id: str) -> bool:
    """Test partition (20% of the IDs), identical for every detector of a dataset."""
    h = hashlib.md5(f"{SPLIT_SEED}:{_id}".encode("utf-8")).hexdigest()
    return (int(h[:8], 16) % 100) < int(round(TEST_FRACTION * 100))


def _id_is_val(_id: str) -> bool:
    """Validation partition (20% of the non-test IDs), used for model selection."""
    h = hashlib.md5(f"{SPLIT_SEED}:val:{_id}".encode("utf-8")).hexdigest()
    return (int(h[:8], 16) % 100) < int(round(VAL_FRACTION_OF_NONTEST * 100))


def _assign_split(corpus: pd.DataFrame) -> pd.DataFrame:
    def _label(_id: str) -> str:
        if _id_is_test(_id):
            return "test"
        return "val" if _id_is_val(_id) else "train"

    corpus["split"] = corpus["ID"].map(_label)
    return corpus


def run(roots: dict[str, str], pairs: list[tuple[str, str]], out_dir: str) -> int:
    os.makedirs(out_dir, exist_ok=True)
    summary_rows = []
    for detector, dataset in pairs:
        root = roots[dataset]
        if not os.path.isdir(root):
            print(f"[corpus] {root} missing -> skip {detector} @ {dataset}")
            continue
        corpus = build_one(root, detector, dataset)
        if corpus is None:
            continue
        out_path = os.path.join(out_dir, f"{detector}_{dataset}.parquet")
        corpus.to_parquet(out_path, index=False)
        split_counts = corpus["split"].value_counts().to_dict()
        print(f"  -> {out_path}: {len(corpus)} rows, split {split_counts}")
        summary_rows.append({
            "detector": detector, "dataset": dataset, "rows": len(corpus),
            "n_real": int((corpus["label"] == "REAL").sum()),
            "n_fake": int((corpus["label"] == "FAKE").sum()),
            "n_adversarial": int(corpus["is_adversarial"].sum()),
            "n_evaded": int(corpus["evaded"].sum()),
            "n_train": split_counts.get("train", 0),
            "n_val": split_counts.get("val", 0),
            "n_test": split_counts.get("test", 0),
            "dominant_feature": dominant_feature(decisive_feature_by_id(root, detector)),
        })
    if not summary_rows:
        print("[corpus] nothing built.")
        return 1
    summary = pd.DataFrame(summary_rows)
    summary.to_csv(os.path.join(out_dir, "corpus_summary.csv"), index=False)
    print(summary.to_string(index=False))
    return 0


def main() -> int:
    p = argparse.ArgumentParser(description="Build the RQ3 fine-tuning corpus.")
    p.add_argument("--atn-root", default=FULL_ATTACK_ROOTS["ATN"])
    p.add_argument("--isot-root", default=FULL_ATTACK_ROOTS["ISOT"])
    p.add_argument("--out-dir", default=CORPUS_DIR)
    a = p.parse_args()
    return run({"ATN": a.atn_root, "ISOT": a.isot_root}, PAIRS, a.out_dir)


if __name__ == "__main__":
    raise SystemExit(main())
