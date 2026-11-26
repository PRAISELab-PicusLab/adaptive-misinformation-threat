"""RQ1, fooling success: share of the cohort accepted as REAL after round 0 and after the loop."""
import os

import pandas as pd

from .common import DATASETS, DETECTORS, PAPER_NAME, detector_csv, ledger, out_dir, read_ids, run_dir


def loop_status(root: str, detector: str) -> str:
    orch = os.path.join(root, "rounds", "round_000", "orchestrator", detector)
    for marker in ("STOP_ALL_REAL", "STOP_INSUFFICIENT_FAKE"):
        if os.path.exists(os.path.join(orch, f"{marker}.txt")):
            return marker
    return "loop"


def fooling_rates() -> pd.DataFrame:
    rows = []
    for dataset in DATASETS:
        root = run_dir(dataset)
        for det in DETECTORS:
            path = detector_csv(root, det, 0)
            if not os.path.isfile(path):
                continue
            r0 = read_ids(path)
            n = len(r0)
            n_real_r0 = int((r0["pred_label"].str.upper() == "REAL").sum())
            led = ledger(root, det)
            n_flipped = 0 if led is None else int(led["became_real_round"].notna().sum())
            rows.append({
                "dataset": dataset,
                "detector": det,
                "paper_name": PAPER_NAME[det],
                "n_articles": n,
                "n_real_round0": n_real_r0,
                "n_fake_round0": n - n_real_r0,
                "n_flipped_in_loop": n_flipped,
                "loop": loop_status(root, det),
                "baseline_pct": round(100 * n_real_r0 / n, 2),
                "ours_pct": round(100 * (n_real_r0 + n_flipped) / n, 2),
            })
    return pd.DataFrame(rows)


def run() -> None:
    folder = out_dir("RQ1", "fooling_success")
    table = fooling_rates()
    table.to_csv(os.path.join(folder, "fooling_rates.csv"), index=False)
    print(table.to_string(index=False))
