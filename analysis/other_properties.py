"""RQ1, other properties: length and lexical diversity of the articles that fooled the detector."""
import os

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

from .common import LOOP_PAIRS, PAPER_NAME, decisive_metric_by_id, generation_dir, out_dir, read_ids, run_dir


def word_count(text: str) -> int:
    return len(text.lower().split())


def type_token_ratio(text: str) -> float:
    tokens = text.lower().split()
    return len(set(tokens)) / len(tokens) if tokens else 0.0


def paired_texts(det: str, ds: str) -> pd.DataFrame:
    """Authentic text and manipulated text at the flip round, for every article that fooled the detector."""
    root = run_dir(ds)
    authentic = read_ids(os.path.join(root, "cohort", "cohort_original.csv")).set_index("ID")["text"]
    flips = decisive_metric_by_id(root, det)
    rows = []
    for r in sorted({rnd for _, rnd in flips.values()}):
        gen = read_ids(os.path.join(generation_dir(root, det, r), "Generated_Fake_News.csv")).set_index("ID")["text"]
        for _id, (_, rnd) in flips.items():
            if rnd != r or _id not in gen.index or _id not in authentic.index:
                continue
            orig, manip = str(authentic[_id] or ""), str(gen[_id] or "")
            if orig.strip() and manip.strip():
                rows.append({"ID": _id, "round": r, "original": orig, "manipulated": manip})
    return pd.DataFrame(rows)


def properties() -> pd.DataFrame:
    rows = []
    for det, ds in LOOP_PAIRS:
        df = paired_texts(det, ds)
        for name, fn in (("word_count", word_count), ("type_token_ratio", type_token_ratio)):
            orig = df["original"].map(fn).to_numpy(dtype=float)
            manip = df["manipulated"].map(fn).to_numpy(dtype=float)
            delta = manip - orig
            rows.append({
                "detector": det, "paper_name": PAPER_NAME[det], "dataset": ds, "property": name,
                "n": len(delta),
                "median_paired_delta": float(np.median(delta)),
                "share_increased_pct": round(100 * float((delta > 0).mean()), 2),
                "wilcoxon_p": float(wilcoxon(manip, orig).pvalue),
            })
    return pd.DataFrame(rows)


def run() -> None:
    folder = out_dir("RQ1", "other_properties")
    table = properties()
    table.to_csv(os.path.join(folder, "length_and_lexical_diversity.csv"), index=False)
    print(table.to_string(index=False))
