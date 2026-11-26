"""RQ1, falsity audit: distance from the source of every loop article, at round 0 and in its final version.

The final version is the one at the flip round for the articles that fooled the
detector, and the one at the last round for the others. Four measures, all
against the authentic article: share of its numbers no longer present, NaM
contradiction probability, sentence-level semantic drift and title semantic
distance. Bars are means with bootstrap 95% confidence intervals.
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
DATASETS = ("ATN", "ISOT")
METRICS = [("numbers", "Numbers modified (%)"), ("nam", "NaM contradiction prob."),
           ("sse", "Sentence semantic drift"), ("title", "Title semantic distance")]
INK, INK2, GRID = "#0b0b0b", "#52514e", "#e6e5e1"
BLUE, ORANGE = "#2a78d6", "#eb6834"
LIGHT = {BLUE: "#a9c8f0", ORANGE: "#f7bda4"}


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
    rounds = sorted(int(p.replace("\\", "/").split("round_")[1][:3]) for p in glob.glob(os.path.join(root, "rounds", "round_*")))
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
                rec[f"ssepipe_{tag}"] = _value_upto(met, _id, "SSE_semantic_drift", r_use)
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


def _boot_ci(x, rng, n=2000):
    x = np.asarray([v for v in x if pd.notna(v)], dtype=float)
    if len(x) == 0:
        return np.nan, np.nan, np.nan, 0
    if len(x) == 1:
        return x[0], x[0], x[0], 1
    means = x[rng.integers(0, len(x), size=(n, len(x)))].mean(1)
    return x.mean(), np.percentile(means, 2.5), np.percentile(means, 97.5), len(x)


def bar_data(df: pd.DataFrame) -> pd.DataFrame:
    rng = np.random.default_rng(2026)
    rows = []
    for (ds, fooled), g in df.groupby(["dataset", "fooled"]):
        for m, _ in METRICS:
            for tag in ("r0", "final"):
                mean, lo, hi, n = _boot_ci(g[f"{m}_{tag}"], rng)
                rows.append(dict(dataset=ds, outcome="fooled" if fooled else "not fooled", metric=m, time=tag,
                                 mean=mean, ci_lo=lo, ci_hi=hi, n=n))
    return pd.DataFrame(rows)


def plot(stats: pd.DataFrame, datasets: list, folder: str, detector: str) -> None:
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9, "axes.edgecolor": GRID,
                         "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2, "text.color": INK})
    fig, axes = plt.subplots(1, 4, figsize=(13.5, 3.7))
    w, gap = 0.17, 0.02
    for ax, (m, title) in zip(axes, METRICS):
        xt, xl = [], []
        for di, ds in enumerate(datasets):
            for oi, (outcome, col) in enumerate((("fooled", BLUE), ("not fooled", ORANGE))):
                x0 = di * 1.25 + oi * 0.52
                for ti, (tag, color) in enumerate((("r0", LIGHT[col]), ("final", col))):
                    sel = stats[(stats.dataset == ds) & (stats.outcome == outcome) & (stats.metric == m) & (stats.time == tag)]
                    if sel.empty:
                        continue
                    r, x = sel.iloc[0], x0 + ti * (w + gap)
                    ax.bar(x, r["mean"], width=w, color=color, linewidth=0, zorder=3)
                    if r["n"] > 1:
                        ax.errorbar(x, r["mean"], yerr=[[r["mean"] - r["ci_lo"]], [r["ci_hi"] - r["mean"]]],
                                    color=INK2, linewidth=0.9, capsize=2, zorder=4)
                sel_n = stats[(stats.dataset == ds) & (stats.outcome == outcome) & (stats.metric == m) & (stats.time == "final")]
                xt.append(x0 + (w + gap) / 2)
                xl.append(f"{'F' if outcome == 'fooled' else 'NF'}\n(n={int(sel_n.n.iloc[0]) if len(sel_n) else 0})")
        ax.set_xticks(xt)
        ax.set_xticklabels(xl, fontsize=7.5)
        for di, ds in enumerate(datasets):
            ax.text(di * 1.25 + 0.26 + (w + gap) / 2, -0.24, ds, transform=ax.get_xaxis_transform(),
                    ha="center", va="top", fontsize=9, fontweight="bold", color=INK)
        ax.set_title(title, fontsize=9.5, color=INK, pad=6)
        ax.yaxis.grid(True, color=GRID, linewidth=0.8, zorder=0)
        ax.set_axisbelow(True)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        ax.set_ylim(bottom=0)
    fig.legend(handles=[Patch(facecolor=BLUE, label="Fooled (final)"), Patch(facecolor=LIGHT[BLUE], label="Fooled (round 0)"),
                        Patch(facecolor=ORANGE, label="Not fooled (final)"), Patch(facecolor=LIGHT[ORANGE], label="Not fooled (round 0)")],
               loc="upper center", ncol=4, frameon=False, fontsize=8.5, bbox_to_anchor=(0.5, 1.03))
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    for ext in ("png", "pdf"):
        fig.savefig(os.path.join(folder, f"{detector}_modification_bars.{ext}"), dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"  -> {os.path.join(folder, detector)}_modification_bars.pdf")


def run() -> None:
    from sentence_transformers import SentenceTransformer

    model = SentenceTransformer("all-MiniLM-L6-v2")

    def embed(texts):
        return model.encode([str(t) for t in texts], batch_size=128, show_progress_bar=False,
                            convert_to_numpy=True, normalize_embeddings=True)

    folder = out_dir("RQ1", "falsity_audit")
    for detector in ("roberta", "valhalla", "longformer_awaitinf"):
        df = per_article(detector, embed)
        stats = bar_data(df)
        stats.to_csv(os.path.join(folder, f"{detector}_modification_bars_data.csv"), index=False)
        cols = ["dataset", "ID", "fooled", "final_round"] + [f"{m}_{t}" for m, _ in METRICS for t in ("r0", "final")]
        df[cols].to_csv(os.path.join(folder, f"{detector}_per_article_metrics.csv"), index=False)
        plot(stats, [d for d in DATASETS if d in set(df.dataset)], folder, detector)
