"""RQ3, metric each detector is most sensitive to: metric selected in the round that fooled the detector."""
import os

import pandas as pd

from .common import LOOP_PAIRS, METRIC_NAME, PAPER_NAME, decisive_metric_by_id, out_dir, run_dir


def decisive_counts() -> pd.DataFrame:
    rows = []
    for det, ds in LOOP_PAIRS:
        flips = decisive_metric_by_id(run_dir(ds), det)
        counts = pd.Series([m for m, _ in flips.values()]).value_counts()
        for metric, count in counts.items():
            rows.append({"detector": det, "paper_name": PAPER_NAME[det], "dataset": ds,
                         "metric": metric, "paper_metric": METRIC_NAME.get(metric, metric),
                         "count": int(count), "n_fooled": len(flips),
                         "share_pct": round(100 * count / len(flips), 1)})
    return pd.DataFrame(rows)


def run() -> None:
    folder = out_dir("RQ3", "dominant_metric")
    counts = decisive_counts()
    counts.to_csv(os.path.join(folder, "decisive_metrics.csv"), index=False)
    dominant = counts.sort_values("count", ascending=False).groupby(["detector", "dataset"], sort=False).head(1)
    dominant.to_csv(os.path.join(folder, "dominant_metric.csv"), index=False)
    print(dominant.to_string(index=False))
