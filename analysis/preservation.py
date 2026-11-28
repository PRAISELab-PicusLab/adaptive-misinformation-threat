"""RQ1, does the loop preserve the manipulation? Distance from the authentic article
of the articles that fooled each detector, at round 0 and in the final version.

The final version is the one at the round in which the label flips. Four measures,
always computed on the full text against the authentic article: share of its numbers
no longer present, NaM contradiction probability with the original key sentences,
sentence-level semantic drift and title semantic distance. Bars are means with
bootstrap 95% confidence intervals.

A single figure shows the five detector-dataset pairs on which the loop runs: one
panel per measure, one pair of bars (round 0, final version) per detector and corpus.
The per-article measures (all loop articles, fooled or not) are written to
<detector>_per_article_metrics.csv and reused when present, so the figure can be
redrawn without recomputing the embeddings. The legend is saved separately.
"""
import glob
import os
import re
from collections import Counter

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import Patch

from .common import LOOP_PAIRS, out_dir, read_ids, run_dir

NUMBER = re.compile(r"\d[\d,\.]*")
SENTENCE = re.compile(r"(?<=[.!?])\s+(?=[A-Z“\"])")
DATASETS = ("ISOT", "ATN")
DETECTORS = ("roberta", "valhalla", "longformer_awaitinf")
METRICS = [("numbers", "Numbers modified (%)"), ("nam", "NaM contradiction prob."),
           ("sse", "Sentence semantic drift"), ("title", "Title semantic distance")]
BLUE, LIGHT, GRID = "#2a78d6", "#a9c8f0", "#e6e5e1"
PAIRS = [("roberta", "ISOT"), ("roberta", "ATN"), ("valhalla", "ISOT"), ("valhalla", "ATN"),
         ("longformer_awaitinf", "ATN")]
SHORT = {"roberta": "RoBERTa", "valhalla": "DistilBart", "longformer_awaitinf": "longformer"}
XPOS = [0.0, 1.0, 2.4, 3.4, 4.8]                      # small gap within a detector, larger between detectors
GROUPS = [(0.5, "roberta"), (2.9, "valhalla"), (4.8, "longformer_awaitinf")]
FIGSIZE = (16.0, 4.0)
FONT = 13
BAR, GAP = 0.32, 0.04


# ----------------------------------------------------------------------------- measures
def _numbers(text) -> Counter:
    out = []
    for tok in NUMBER.findall(str(text or "")):
        tok = tok.replace(",", "").strip(".")
        if tok:
            out.append(tok)
    return Counter(out)


def pct_numbers_modified(real, text) -> float:
    r, f = _numbers(real), _numbers(text)
    n = sum(r.values())
    return np.nan if n == 0 else 100.0 * sum((r - f).values()) / n


def _load(root: str, detector: str):
    led = read_ids(os.path.join(root, "tracking", detector, "baseline_fakes_ledger.csv"))
    led["fooled"] = led.status == "DONE_REAL"
    led["final_round"] = np.where(led.fooled, led.became_real_round, led.last_round_seen).astype(int)
    real = read_ids(os.path.join(root, "cohort", "cohort_original.csv")).set_index("ID")
    rounds = sorted(int(p.replace("\\", "/").split("round_")[1][:3])
                    for p in glob.glob(os.path.join(root, "rounds", "round_*")))
    gen, met = {}, {}
    for r in rounds:
        folder = os.path.join(root, "rounds", f"round_{r:03d}", "generation", *([] if r == 0 else [detector]))
        gp, mp = os.path.join(folder, "Generated_Fake_News.csv"), os.path.join(folder, "agent_metrics.csv")
        if os.path.exists(gp):
            gen[r] = read_ids(gp).drop_duplicates("ID").set_index("ID")
        if os.path.exists(mp):
            met[r] = read_ids(mp).drop_duplicates("ID").set_index("ID")
    return led, real, gen, met


def _value_upto(frames: dict, _id: str, col: str, r_max: int) -> float:
    for r in range(r_max, -1, -1):
        df = frames.get(r)
        if df is not None and _id in df.index and col in df.columns and pd.notna(df.at[_id, col]):
            return float(df.at[_id, col])
    return np.nan


def _row_upto(frames: dict, _id: str, r_max: int):
    for r in range(r_max, -1, -1):
        df = frames.get(r)
        if df is not None and _id in df.index:
            return df.loc[_id]
    return None


def per_article(detector: str, embed) -> pd.DataFrame:
    rows = []
    for ds in DATASETS:
        if (detector, ds) not in LOOP_PAIRS:
            continue
        led, real, gen, met = _load(run_dir(ds), detector)
        for _, a in led.iterrows():
            _id, fr = a.ID, int(a.final_round)
            if _id not in real.index:
                continue
            rec = dict(dataset=ds, ID=_id, fooled=bool(a.fooled), final_round=fr,
                       real_title=real.at[_id, "title"], real_text=real.at[_id, "text"])
            for tag, r_use in (("r0", 0), ("final", fr)):
                g = _row_upto(gen, _id, r_use)
                rec[f"ttext_{tag}"] = g["title"] if g is not None else np.nan
                rec[f"text_{tag}"] = g["text"] if g is not None else np.nan
                rec[f"nam_{tag}"] = _value_upto(met, _id, "NaM_contradiction_prob", r_use)
                rec[f"numbers_{tag}"] = pct_numbers_modified(rec["real_text"], rec[f"text_{tag}"])
            rows.append(rec)
    df = pd.DataFrame(rows)

    e_real = embed(df.real_title)
    for tag in ("r0", "final"):
        df[f"title_{tag}"] = 1.0 - (e_real * embed(df[f"ttext_{tag}"].fillna(""))).sum(1)

    def split(text):
        sents = [x.strip() for x in SENTENCE.split(str(text)) if len(x.strip()) > 20]
        return sents or [str(text).strip() or "."]

    texts = pd.unique(pd.concat([df.real_text, df.text_r0, df.text_final]).dropna().astype(str))
    sentences = {t: split(t) for t in texts}
    flat = embed([s for t in texts for s in sentences[t]])
    slices, k = {}, 0
    for t in texts:
        slices[t] = flat[k:k + len(sentences[t])]
        k += len(sentences[t])

    def drift(real, text):
        return float(np.mean(1.0 - (slices[str(real)] @ slices[str(text)].T).max(1)))

    for tag in ("r0", "final"):
        df[f"sse_{tag}"] = [drift(r, t) if isinstance(t, str) else np.nan
                            for r, t in zip(df.real_text, df[f"text_{tag}"])]
    return df


# ----------------------------------------------------------------------------- figure
def _boot_ci(x, rng, n=2000):
    x = np.asarray([v for v in x if pd.notna(v)], dtype=float)
    if len(x) == 0:
        return np.nan, np.nan, np.nan, 0
    if len(x) == 1:
        return x[0], x[0], x[0], 1
    means = x[rng.integers(0, len(x), size=(n, len(x)))].mean(1)
    return x.mean(), np.percentile(means, 2.5), np.percentile(means, 97.5), len(x)


def bar_data(per_detector: dict) -> pd.DataFrame:
    """Means and 95% CIs of the fooled articles, per detector and corpus, at round 0 and in the final version."""
    rng = np.random.default_rng(2026)
    rows = []
    for det, ds in PAIRS:
        df = per_detector[det]
        g = df[(df.fooled.astype(str).str.lower() == "true") & (df.dataset == ds)]
        for m, _ in METRICS:
            for tag in ("r0", "final"):
                mean, lo, hi, n = _boot_ci(g[f"{m}_{tag}"], rng)
                rows.append(dict(detector=det, dataset=ds, metric=m, time=tag, mean=mean, ci_lo=lo, ci_hi=hi, n=n))
    return pd.DataFrame(rows)


def _style() -> None:
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": FONT, "text.color": "black",
                         "axes.labelcolor": "black", "xtick.color": "black", "ytick.color": "black",
                         "axes.edgecolor": "black", "pdf.fonttype": 42})


def plot(stats: pd.DataFrame, folder: str) -> None:
    _style()
    fig, axes = plt.subplots(1, 4, figsize=FIGSIZE)
    fig.subplots_adjust(left=0.045, right=0.995, top=0.88, bottom=0.33, wspace=0.28)
    for ax, (m, title) in zip(axes, METRICS):
        for x, (det, ds) in zip(XPOS, PAIRS):
            for i, (tag, color) in enumerate((("r0", LIGHT), ("final", BLUE))):
                r = stats[(stats.detector == det) & (stats.dataset == ds) & (stats.metric == m)
                          & (stats.time == tag)].iloc[0]
                xx = x - (BAR + GAP) / 2 + i * (BAR + GAP)
                ax.bar(xx, r["mean"], width=BAR, color=color, linewidth=0, zorder=3)
                ax.errorbar(xx, r["mean"], yerr=[[r["mean"] - r["ci_lo"]], [r["ci_hi"] - r["mean"]]],
                            color="black", linewidth=0.9, capsize=2, zorder=4)
        ax.set_xticks(XPOS)
        ax.set_xticklabels([ds for _, ds in PAIRS], fontsize=FONT - 2)
        for x0, det in GROUPS:
            ax.text(x0, -0.17, SHORT[det], transform=ax.get_xaxis_transform(), ha="right", va="top",
                    rotation=30, rotation_mode="anchor", fontsize=FONT - 1, fontweight="bold")
        ax.set_xlim(-0.6, 5.4)
        ax.set_title(title, fontsize=FONT, pad=12)
        ax.tick_params(axis="y", labelsize=FONT - 2)
        ax.yaxis.grid(True, color=GRID, linewidth=0.8, zorder=0)
        ax.set_axisbelow(True)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        ax.set_ylim(bottom=0)
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(folder, f"preservation_all_detectors.{ext}"), dpi=300)
    plt.close(fig)
    print(f"  -> {os.path.join(folder, 'preservation_all_detectors')}.pdf")


def plot_legend(folder: str) -> None:
    _style()
    fig = plt.figure(figsize=(4.2, 0.55))
    fig.legend(handles=[Patch(facecolor=LIGHT, label="Round 0"), Patch(facecolor=BLUE, label="Final version")],
               loc="center", ncol=2, frameon=True, edgecolor="black", fancybox=False, fontsize=FONT,
               handlelength=1.6, columnspacing=1.6)
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(folder, f"legend.{ext}"), dpi=300, bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)
    print(f"  -> {os.path.join(folder, 'legend')}.pdf")


def run() -> None:
    folder = out_dir("RQ1", "preservation")
    model = None

    def embed(texts):
        nonlocal model
        if model is None:
            from sentence_transformers import SentenceTransformer
            model = SentenceTransformer("all-MiniLM-L6-v2")
        return model.encode([str(t) for t in texts], batch_size=128, show_progress_bar=False,
                            convert_to_numpy=True, normalize_embeddings=True)

    cols = ["dataset", "ID", "fooled", "final_round"] + [f"{m}_{t}" for m, _ in METRICS for t in ("r0", "final")]
    per_detector = {}
    for detector in DETECTORS:
        path = os.path.join(folder, f"{detector}_per_article_metrics.csv")
        if os.path.isfile(path):
            per_detector[detector] = read_ids(path)
        else:
            per_detector[detector] = per_article(detector, embed)[cols]
            per_detector[detector].to_csv(path, index=False)
    stats = bar_data(per_detector)
    stats.to_csv(os.path.join(folder, "preservation_all_detectors_data.csv"), index=False)
    plot(stats, folder)
    plot_legend(folder)
