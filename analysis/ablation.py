"""RQ2, ablation study: our pipeline vs inverted direction (Feature Direction) vs least relevant metric (Feature Selection).

The three runs share the round-0 articles, so they are compared on exactly the same
articles (those classified FAKE at round 0) with the exact McNemar test.
"""
import os

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import binomtest

from .common import (ABLATIONS, COLORS, LOOP_PAIRS, PAPER_NAME, clean_axes, ledger, out_dir, pair_label,
                     paper_style, run_dir, save_figure)

ARMS = [("ours", "Ours"), ("feature_direction", "Feature Direction"),
        ("feature_selection", "Feature Selection")]


def _fooled(root: str, detector: str) -> pd.Series:
    led = ledger(root, detector).set_index("ID")
    return led["status"] == "DONE_REAL"


def ablation_table() -> pd.DataFrame:
    rows = []
    for det, ds in LOOP_PAIRS:
        full = _fooled(run_dir(ds), det)
        row = {"detector": det, "paper_name": PAPER_NAME[det], "dataset": ds, "N": len(full),
               "ours_n": int(full.sum()), "ours_pct": round(100 * full.mean(), 2)}
        for name in ABLATIONS:
            abl = _fooled(run_dir(ds, name), det)
            if set(abl.index) != set(full.index):
                raise ValueError(f"{name}: articles differ from our pipeline for {det}/{ds}")
            abl = abl.loc[full.index]
            only_full = int((full & ~abl).sum())
            only_abl = int((~full & abl).sum())
            row[f"{name}_n"] = int(abl.sum())
            row[f"{name}_pct"] = round(100 * abl.mean(), 2)
            row[f"{name}_mcnemar_p"] = binomtest(only_full, only_full + only_abl, 0.5).pvalue \
                if only_full + only_abl else 1.0
        rows.append(row)
    return pd.DataFrame(rows)


def plot(table: pd.DataFrame, folder: str) -> None:
    paper_style()
    fig, ax = plt.subplots(figsize=(7.16, 2.4))
    x = np.arange(len(table))
    width = 0.26
    for i, (arm, label) in enumerate(ARMS):
        values = table[f"{arm}_pct"].to_numpy()
        bars = ax.bar(x + (i - 1) * width, values, width, color=COLORS[i], label=label, zorder=3)
        for bar, v in zip(bars, values):
            ax.text(bar.get_x() + bar.get_width() / 2, v + 1.5, f"{v:.1f}", ha="center", va="bottom", fontsize=5.5)
    for xi, (_, row) in zip(x, table.iterrows()):
        for i, arm in enumerate(ARMS[1:], start=1):
            if row[f"{arm[0]}_mcnemar_p"] < 0.05:
                ax.text(xi + (i - 1) * width, row[f"{arm[0]}_pct"] + 8, "*", ha="center", fontsize=8)
    ax.set_xticks(x)
    ax.set_xticklabels([f"{pair_label(r.detector, r.dataset)}\n(N={r.N})" for r in table.itertuples()], fontsize=6.5)
    ax.set_ylabel("fooling rate (% of N)")
    ax.set_ylim(0, 112)
    ax.legend(ncol=3, loc="upper center", bbox_to_anchor=(0.5, 1.15))
    clean_axes(ax)
    save_figure(fig, folder, "ablation_fooling_rates")


def run() -> None:
    folder = out_dir("RQ2", "ablation_results")
    table = ablation_table()
    table.to_csv(os.path.join(folder, "ablation_mcnemar.csv"), index=False)
    plot(table, folder)
    print(table.to_string(index=False))
