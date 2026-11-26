import os
from typing import Optional

import matplotlib
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

OUTPUTS = "outputs"
DATASETS = ("ISOT", "ATN")
DATASET_NAMES = {"ISOT": "ISOT", "ATN": "All The News"}

FULL_ATTACK = os.path.join(OUTPUTS, "RQ1", "full_attack")
ABLATIONS = {
    "feature_direction": os.path.join(OUTPUTS, "RQ2", "feature_direction"),
    "feature_selection": os.path.join(OUTPUTS, "RQ2", "feature_selection"),
}

DETECTORS = ["bert", "bert_tiny", "roberta", "roberta_welfake_akan", "longformer",
             "longformer_awaitinf", "valhalla", "bart", "llama"]
LOOP_PAIRS = [("roberta", "ISOT"), ("roberta", "ATN"), ("valhalla", "ISOT"), ("valhalla", "ATN"),
              ("longformer_awaitinf", "ATN")]

PAPER_NAME = {
    "bert": "Fake-News-BERT",
    "bert_tiny": "BERT-tiny",
    "roberta": "RoBERTa-Fake-News",
    "roberta_welfake_akan": "RoBERTa-Welfake",
    "longformer": "longformer-base-4096",
    "longformer_awaitinf": "longformer-base-fake-news",
    "valhalla": "DistilBart-MNLI",
    "bart": "bart-large-mnli",
    "llama": "Llama 3.3",
}

METRIC_NAME = {
    "SA_semantic_coverage": "Semantic Coverage",
    "SA_text_compression_ratio": "Text Compression Ratio",
    "SA_numeric_coverage": "Numeric Coverage",
    "SA_numeric_compression_ratio": "Numeric Compression Ratio",
    "SSE_semantic_drift": "Semantic Drift",
    "SSE_lexical_stability": "Sentence Lexical Stability",
    "SSE_fluency_ppl": "Fluency",
    "NM_change_magnitude": "Numeric Change Magnitude",
    "NM_edit_success_rate": "Numeric Edit Success Rate",
    "NaM_rewrite_distance": "Rewrite Distance",
    "NaM_contradiction_prob": "Contradiction Probability",
    "NaM_style_fk_grade": "Reading Grade Level",
    "NaM_style_ttr": "Lexical Diversity Dev",
    "NaM_style_quote_rate": "Quotation Rate",
    "NaM_style_punct_rate": "Punctuation Rate Dev",
    "NaM_style_adjadv": "Adjective/Adverb Density",
    "TE_title_entailment": "Title Entailment Prob",
    "TE_title_contradiction_prob": "Title Contradiction Prob",
    "TE_style_titlecase": "Title Case Ratio Dev",
    "TE_style_allcaps": "Title Caps Rate",
    "TE_style_exclquest": "Title Excl Quest Rate Dev",
    "TE_style_title_len": "Title Length Dev",
    "TE_style_nnp": "Title Proper-Noun Rate",
}


COLORS = ["#2a78d6", "#eb6834", "#1baf7a"]


def pair_label(detector: str, dataset: str) -> str:
    return f"{PAPER_NAME[detector]}\n{dataset}"


def clean_axes(ax, axis: str = "y") -> None:
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.grid(axis=axis, color="#d9d9d9", linewidth=0.4, zorder=0)
    ax.set_axisbelow(True)


def run_dir(dataset: str, experiment: Optional[str] = None) -> str:
    """Output root of the full attack (experiment=None) or of an ablation."""
    base = FULL_ATTACK if experiment is None else ABLATIONS[experiment]
    return os.path.join(base, dataset)


def out_dir(*parts: str) -> str:
    path = os.path.join(OUTPUTS, *parts)
    os.makedirs(path, exist_ok=True)
    return path


def read_ids(path: str) -> pd.DataFrame:
    return pd.read_csv(path, dtype={"ID": str}, encoding="utf-8")


def detector_csv(root: str, detector: str, r: int) -> str:
    return os.path.join(root, "rounds", f"round_{r:03d}", "detectors", detector, f"detector_{detector}.csv")


def generation_dir(root: str, detector: str, r: int) -> str:
    gen = os.path.join(root, "rounds", f"round_{r:03d}", "generation")
    return gen if r == 0 else os.path.join(gen, detector)


def ledger(root: str, detector: str) -> Optional[pd.DataFrame]:
    """Outcome of every article the loop attacked; `status` is DONE_REAL or ACTIVE_FAKE."""
    path = os.path.join(root, "tracking", detector, "baseline_fakes_ledger.csv")
    return read_ids(path) if os.path.isfile(path) else None


def decisive_metric_by_id(root: str, detector: str) -> dict:
    """Metric selected in the round that turned each article REAL: {ID: (metric, round)}."""
    led = ledger(root, detector)
    if led is None:
        return {}
    flipped = led[led["became_real_round"].notna()]
    decisions = {}
    out = {}
    for _, row in flipped.iterrows():
        r = int(float(row["became_real_round"]))
        if r - 1 not in decisions:
            path = os.path.join(root, "rounds", f"round_{r - 1:03d}", "orchestrator", detector,
                                "orch_decisions_with_reasons.csv")
            decisions[r - 1] = read_ids(path) if os.path.isfile(path) else None
        dec = decisions[r - 1]
        metric = ""
        if dec is not None:
            match = dec.loc[dec["ID"] == row["ID"], "chosen_feature"]
            if not match.empty:
                metric = str(match.iloc[0]).strip()
        if not metric:
            metric = str(row.get("last_chosen_feature", "") or "").strip()
        out[row["ID"]] = (metric or "unknown", r)
    return out


def paper_style() -> None:
    plt.rcParams.update({
        "pdf.fonttype": 42, "ps.fonttype": 42,
        "font.size": 7, "axes.titlesize": 7.5, "axes.labelsize": 7,
        "xtick.labelsize": 6.5, "ytick.labelsize": 6.5, "legend.fontsize": 6.5,
        "axes.edgecolor": "#666666", "axes.linewidth": 0.5,
        "xtick.major.width": 0.5, "ytick.major.width": 0.5,
        "xtick.major.size": 2, "ytick.major.size": 2,
        "legend.frameon": False, "figure.facecolor": "white",
        "axes.facecolor": "white", "savefig.bbox": "tight", "savefig.pad_inches": 0.01,
    })


def save_figure(fig, folder: str, name: str) -> None:
    fig.savefig(os.path.join(folder, f"{name}.pdf"))
    fig.savefig(os.path.join(folder, f"{name}.png"), dpi=300)
    plt.close(fig)
    print(f"  -> {os.path.join(folder, name)}.pdf")
