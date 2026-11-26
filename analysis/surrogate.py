"""Appendix, fitting the surrogate: how closely each frozen surrogate reproduces its detector at round 0."""
import json
import os

import joblib
import pandas as pd
from sklearn.metrics import balanced_accuracy_score, roc_auc_score

from .common import LOOP_PAIRS, PAPER_NAME, detector_csv, out_dir, read_ids, run_dir


def fidelity() -> pd.DataFrame:
    rows = []
    for det, ds in LOOP_PAIRS:
        root = run_dir(ds)
        frozen = os.path.join(root, "meta_frozen", det)
        with open(os.path.join(frozen, "feature_meta.json"), encoding="utf-8") as f:
            features = json.load(f)["feature_cols"]
        pipe = joblib.load(os.path.join(frozen, "meta_model_pipe.pkl"))
        metrics = read_ids(os.path.join(root, "rounds", "round_000", "generation", "agent_metrics.csv"))
        labels = read_ids(detector_csv(root, det, 0))[["ID", "pred_label"]]
        df = metrics.merge(labels, on="ID")
        y = (df["pred_label"].str.upper() == "REAL").astype(int).to_numpy()
        prob = pipe.predict_proba(df[features])[:, 1]
        pred = pipe.predict(df[features])
        fake = y == 0
        rows.append({
            "detector": det, "paper_name": PAPER_NAME[det], "dataset": ds, "n": len(y),
            "n_fake": int(fake.sum()), "fake_pct": round(100 * fake.mean(), 1),
            "roc_auc": round(roc_auc_score(y, prob), 4),
            "balanced_accuracy": round(balanced_accuracy_score(y, pred), 4),
            "fake_fidelity": round(float((pred[fake] == 0).mean()), 4),
            "n_selected_metrics": len(features),
        })
    return pd.DataFrame(rows)


def coefficients() -> pd.DataFrame:
    parts = []
    for det, ds in LOOP_PAIRS:
        coef = pd.read_csv(os.path.join(run_dir(ds), "meta_frozen", det, "meta_model_coefficients.csv"))
        parts.append(coef.assign(detector=det, dataset=ds))
    return pd.concat(parts, ignore_index=True)


def run() -> None:
    folder = out_dir("appendix", "surrogate")
    table = fidelity()
    table.to_csv(os.path.join(folder, "surrogate_fidelity.csv"), index=False)
    coefficients().to_csv(os.path.join(folder, "surrogate_coefficients.csv"), index=False)
    print(table.to_string(index=False))
