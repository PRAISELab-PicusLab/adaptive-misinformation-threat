"""RQ3, improving the detectors: base vs on-target fine-tuned checkpoints on the held-out test split."""
import os

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .common import COLORS, LOOP_PAIRS, OUTPUTS, clean_axes, paper_style, save_figure

RESULTS = os.path.join(OUTPUTS, "RQ3", "fine_tuning", "evaluation", "finetuning_results.csv")
SHORT = {"roberta": "RoBERTa", "valhalla": "DistilBart", "longformer_awaitinf": "Longformer"}
PANELS = [("recall_fake", "FAKE recall (%)"), ("accuracy", "accuracy (%)"), ("macro_f1", "macro-$F_1$ (%)")]


def plot(results: pd.DataFrame, folder: str) -> None:
    paper_style()
    fig, axes = plt.subplots(1, len(PANELS), figsize=(7.16, 2.0), sharey=True)
    x = np.arange(len(LOOP_PAIRS))
    width = 0.36
    for ax, (col, title) in zip(axes, PANELS):
        for i, (model, label) in enumerate((("base", "Base"), ("on_target", "On-target"))):
            values = [100 * float(results.loc[(results.detector == d) & (results.dataset == s)
                                              & (results.model == model), col].iloc[0]) for d, s in LOOP_PAIRS]
            ax.bar(x + (i - 0.5) * width, values, width, color=COLORS[i], label=label, zorder=3)
        ax.set_title(title)
        ax.set_xticks(x)
        ax.set_xticklabels([f"{SHORT[d]}\n{s}" for d, s in LOOP_PAIRS], fontsize=4.3)
        ax.set_ylim(0, 105)
        clean_axes(ax)
    axes[0].legend(ncol=2, loc="upper center", bbox_to_anchor=(1.7, 1.25))
    save_figure(fig, folder, "finetuning_results")


def run() -> None:
    plot(pd.read_csv(RESULTS), os.path.dirname(RESULTS))
