"""RQ3, metric each detector is most sensitive to: metric selected in the round that fooled the detector."""
import os

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .common import (COLORS, LOOP_PAIRS, METRIC_NAME, PAPER_NAME, clean_axes, decisive_metric_by_id, out_dir,
                     pair_label, paper_style, run_dir, save_figure)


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


def plot(dominant: pd.DataFrame, folder: str) -> None:
    order = {pair: i for i, pair in enumerate(LOOP_PAIRS)}
    dominant = dominant.assign(o=[order[(d, s)] for d, s in zip(dominant.detector, dominant.dataset)]).sort_values("o")
    paper_style()
    fig, ax = plt.subplots(figsize=(3.4, 2.2))
    y = np.arange(len(dominant))[::-1]
    ax.barh(y, dominant["share_pct"], color=COLORS[0], height=0.6, zorder=3)
    for yi, r in zip(y, dominant.itertuples()):
        ax.text(r.share_pct + 1.5, yi, f"{r.paper_metric} ({r.share_pct:.1f}%)", va="center", fontsize=6)
    ax.set_yticks(y)
    ax.set_yticklabels([pair_label(r.detector, r.dataset).replace("\n", " / ") for r in dominant.itertuples()], fontsize=6.5)
    ax.set_xlim(0, 160)
    ax.set_xticks(range(0, 101, 25))
    ax.set_xlabel("share of the articles that fooled the detector (%)")
    clean_axes(ax, axis="x")
    save_figure(fig, folder, "dominant_metric")


def run() -> None:
    folder = out_dir("RQ3", "dominant_metric")
    counts = decisive_counts()
    counts.to_csv(os.path.join(folder, "decisive_metrics.csv"), index=False)
    dominant = counts.sort_values("count", ascending=False).groupby(["detector", "dataset"], sort=False).head(1)
    dominant.to_csv(os.path.join(folder, "dominant_metric.csv"), index=False)
    plot(dominant, folder)
    print(dominant.to_string(index=False))
