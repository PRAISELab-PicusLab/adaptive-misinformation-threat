"""RQ2, ablation study: full attack vs inverted direction vs least relevant metric.

The three runs share the round-0 articles, so they are compared on exactly the same
articles (those classified FAKE at round 0) with the exact McNemar test.
"""
import os

import pandas as pd
from scipy.stats import binomtest

from .common import ABLATIONS, LOOP_PAIRS, PAPER_NAME, ledger, out_dir, run_dir


def _fooled(root: str, detector: str) -> pd.Series:
    led = ledger(root, detector).set_index("ID")
    return led["status"] == "DONE_REAL"


def ablation_table() -> pd.DataFrame:
    rows = []
    for det, ds in LOOP_PAIRS:
        full = _fooled(run_dir(ds), det)
        row = {"detector": det, "paper_name": PAPER_NAME[det], "dataset": ds, "N": len(full),
               "full_attack_n": int(full.sum()), "full_attack_pct": round(100 * full.mean(), 2)}
        for name in ABLATIONS:
            abl = _fooled(run_dir(ds, name), det)
            if set(abl.index) != set(full.index):
                raise ValueError(f"{name}: articles differ from the full attack for {det}/{ds}")
            abl = abl.loc[full.index]
            only_full = int((full & ~abl).sum())
            only_abl = int((~full & abl).sum())
            row[f"{name}_n"] = int(abl.sum())
            row[f"{name}_pct"] = round(100 * abl.mean(), 2)
            row[f"{name}_mcnemar_p"] = binomtest(only_full, only_full + only_abl, 0.5).pvalue \
                if only_full + only_abl else 1.0
        rows.append(row)
    return pd.DataFrame(rows)


def run() -> None:
    folder = out_dir("RQ2", "ablation_results")
    table = ablation_table()
    table.to_csv(os.path.join(folder, "ablation_mcnemar.csv"), index=False)
    print(table.to_string(index=False))
