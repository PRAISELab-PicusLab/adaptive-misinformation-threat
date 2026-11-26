"""RQ1, semantic distance: cosine distance between each manipulated article and its authentic source.

The distance is the `NaM_rewrite_distance` metric (1 - cosine similarity of the
all-MiniLM-L6-v2 embeddings of the authentic and the manipulated article), already
stored in the agent_metrics.csv of every round.
"""
import os

import matplotlib.pyplot as plt
import pandas as pd
from scipy import stats

from .common import (DATASET_NAMES, LOOP_PAIRS, PAPER_NAME, decisive_metric_by_id, generation_dir,
                     out_dir, paper_style, read_ids, run_dir, save_figure)

COLUMN = "NaM_rewrite_distance"
PAIR_COLOR = {
    ("roberta", "ATN"): "#2a78d6",
    ("roberta", "ISOT"): "#e34948",
    ("valhalla", "ATN"): "#008300",
    ("valhalla", "ISOT"): "#4a3aa7",
    ("longformer_awaitinf", "ATN"): "#eda100",
}


def _metrics(root: str, detector: str, r: int) -> pd.DataFrame:
    path = os.path.join(generation_dir(root, detector, r), "agent_metrics.csv")
    return read_ids(path) if os.path.isfile(path) else pd.DataFrame()


def trajectory() -> pd.DataFrame:
    """Median distance of the articles still under attack, per round."""
    rows = []
    for det, ds in LOOP_PAIRS:
        root = run_dir(ds)
        attacked = set(read_ids(os.path.join(root, "tracking", det, "baseline_fake_ids.csv"))["ID"])
        for r in range(0, 11):
            m = _metrics(root, det, r)
            if m.empty:
                break
            if r == 0:
                m = m[m["ID"].isin(attacked)]
            v = m[COLUMN].dropna()
            rows.append({"detector": det, "dataset": ds, "round": r, "n": len(v),
                         "median": v.median(), "q25": v.quantile(0.25), "q75": v.quantile(0.75)})
    return pd.DataFrame(rows)


def distance_at_flip(det: str, ds: str) -> pd.DataFrame:
    """Distance of every article that fooled the detector in the loop, at the round it did so."""
    root = run_dir(ds)
    flips = decisive_metric_by_id(root, det)
    rows = []
    for r in sorted({rnd for _, rnd in flips.values()}):
        m = _metrics(root, det, r).set_index("ID")
        for _id, (_, rnd) in flips.items():
            if rnd == r and _id in m.index:
                rows.append({"ID": _id, "became_real_round": r, "distance": float(m.at[_id, COLUMN])})
    return pd.DataFrame(rows)


def spearman() -> pd.DataFrame:
    """Spearman correlation between flip round and distance, per corpus and per detector."""
    rows = []
    for ds in DATASET_NAMES:
        parts = {det: distance_at_flip(det, d) for det, d in LOOP_PAIRS if d == ds}
        pooled = pd.concat([p for p in parts.values() if p["became_real_round"].nunique() > 1])
        for scope, df in [("all detectors", pooled)] + list(parts.items()):
            rho, p = stats.spearmanr(df["became_real_round"], df["distance"])
            rows.append({"dataset": ds, "scope": scope, "n": len(df), "rho": round(float(rho), 4),
                         "p_value": float(p)})
    return pd.DataFrame(rows)


def plot_trajectory(traj: pd.DataFrame, folder: str) -> None:
    paper_style()
    fig, ax = plt.subplots(figsize=(3.4, 2.3))
    for (det, ds), color in PAIR_COLOR.items():
        sub = traj[(traj.detector == det) & (traj.dataset == ds)].sort_values("round")
        ax.plot(sub["round"], sub["median"], linewidth=1.6, color=color, zorder=3)
    ax.set_xlabel("round", fontsize=8)
    ax.set_ylabel("median cosine distance", fontsize=7.5)
    ax.set_xticks(range(0, 7))
    ax.tick_params(labelsize=7.5)
    ax.set_ylim(0.03, 0.15)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.grid(axis="y", color="#d9d9d9", linewidth=0.4, zorder=0)
    ax.set_axisbelow(True)
    save_figure(fig, folder, "distance_trajectory")

    entries = [(color, f"{PAPER_NAME[det]} / {ds}") for (det, ds), color in PAIR_COLOR.items()]
    nrow = -(-len(entries) // 2)
    height = 0.5 + nrow
    fig = plt.figure(figsize=(3.4, height * 0.20))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.axis("off")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, height)
    for i, (color, label) in enumerate(entries):
        col, row = divmod(i, nrow)
        x0, y = (0.02, 0.58)[col], height - 0.25 - (row + 0.5)
        ax.plot([x0, x0 + 0.05], [y, y], color=color, linewidth=4.0, solid_capstyle="butt")
        ax.text(x0 + 0.07, y, label, fontsize=7.5, color="#111111", va="center", ha="left")
    save_figure(fig, folder, "distance_trajectory_legend")


def run() -> None:
    folder = out_dir("RQ1", "semantic_distance")
    traj = trajectory()
    traj.to_csv(os.path.join(folder, "distance_trajectory.csv"), index=False)
    plot_trajectory(traj, folder)
    sp = spearman()
    sp.to_csv(os.path.join(folder, "spearman_round_vs_distance.csv"), index=False)
    print(traj.round(4).to_string(index=False))
    print(sp.to_string(index=False))
