import os
import json
import inspect
from types import SimpleNamespace

import numpy as np
import pandas as pd

from .metrics_runner import compute_agent_metrics, METRICS_REGISTRY
from .detector_runner import run_detector_on_df
from .orchestrator_iterative import run_orchestrator_round_iterative
from .pipeline_multiagent import run_generation_pipeline
from .meta_model import compute_shap_with_frozen_baseline
from .constants import MIN_ACTIVE_FAKE


METRICS_CSV_NAME = "agent_metrics.csv"
DETECTOR_PREFIX = "detector_"


def _round_tag(r: int) -> str:
    return f"round_{r:03d}"

def _round_dir(root: str, r: int) -> str:
    return os.path.join(root, "rounds", _round_tag(r))

def _gen_root_dir(root: str, r: int) -> str:
    """Generation folder of a round; for rounds >= 1 it contains one subfolder per detector."""
    return os.path.join(_round_dir(root, r), "generation")


def _gen_dir(root: str, r: int, detector: str | None = None) -> str:
    """Generation folder of one detector (round 0 is shared by all detectors)."""
    gen_root = _gen_root_dir(root, r)
    if r == 0 or not detector:
        return gen_root
    return os.path.join(gen_root, detector)

def _det_dir(root: str, r: int, detector: str) -> str:
    return os.path.join(_round_dir(root, r), "detectors", detector)

def _orch_dir(root: str, r: int, detector: str) -> str:
    return os.path.join(_round_dir(root, r), "orchestrator", detector)

def _shap_dir(root: str, r: int, detector: str) -> str:
    return os.path.join(_round_dir(root, r), "shap", detector)

def _meta_frozen_dir(root: str, detector: str) -> str:
    return os.path.join(root, "meta_frozen", detector)

def _tracking_dir(root: str, detector: str) -> str:
    return os.path.join(root, "tracking", detector)


def _trajectory_path(root: str, detector: str) -> str:
    return os.path.join(root, "trajectory", detector, "trajectory.json")


def _json_safe_float(x):
    try:
        v = float(x)
        if not np.isfinite(v):
            return None
        return v
    except Exception:
        return None

def _load_json_dict(path: str) -> dict:
    if not os.path.exists(path) or os.path.getsize(path) == 0:
        return {}
    try:
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
        return data if isinstance(data, dict) else {}
    except Exception:
        return {}

def _save_json_dict(data: dict, path: str) -> None:
    _ensure_dir(os.path.dirname(path) or ".")
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2, sort_keys=True)
    os.replace(tmp, path)

def _update_trajectory_json(
    trajectory_path: str,
    metrics_csv_path: str,
    round_idx: int,
    detector: str,
) -> None:
    """Append the metric values of one round to trajectory.json."""
    if not os.path.exists(metrics_csv_path):
        print(f"[TRAJ] Metrics file missing, cannot update trajectory: {metrics_csv_path}")
        return

    try:
        dfm = pd.read_csv(metrics_csv_path, encoding="utf-8")
    except Exception as e:
        print(f"[TRAJ] Could not read metrics file {metrics_csv_path}: {e}")
        return
    if "ID" not in dfm.columns:
        print(f"[TRAJ] Metrics file has no ID column, cannot update trajectory: {metrics_csv_path}")
        return

    dfm = dfm.copy()
    dfm["ID"] = dfm["ID"].astype(str)
    feature_cols = [f for f in METRICS_REGISTRY.keys() if f in dfm.columns]
    if not feature_cols:
        print(f"[TRAJ] No registry metric columns found in {metrics_csv_path}")
        return

    data = _load_json_dict(trajectory_path)
    data.setdefault("schema_version", 1)
    data["detector"] = str(detector)
    data.setdefault("feature_cols", list(METRICS_REGISTRY.keys()))
    data.setdefault("rounds_updated", [])
    data.setdefault("baseline_medians", {})
    data.setdefault("by_id", {})

    if int(round_idx) == 0 or not data.get("baseline_medians"):
        for feat in feature_cols:
            vals = pd.to_numeric(dfm[feat], errors="coerce")
            med = _json_safe_float(vals.median(skipna=True))
            data["baseline_medians"][feat] = med

    rkey = str(int(round_idx))
    for _, row in dfm.iterrows():
        sid = str(row["ID"])
        id_rec = data["by_id"].setdefault(sid, {"features": {}})
        feats = id_rec.setdefault("features", {})
        for feat in feature_cols:
            rec = feats.setdefault(feat, {})
            rec["baseline_median"] = data.get("baseline_medians", {}).get(feat)
            rec.setdefault("rounds", {})[rkey] = _json_safe_float(row.get(feat))

    rounds = {int(x) for x in data.get("rounds_updated", []) if str(x).lstrip("-").isdigit()}
    rounds.add(int(round_idx))
    data["rounds_updated"] = sorted(rounds)
    data["last_updated_round"] = int(round_idx)
    _save_json_dict(data, trajectory_path)
    print(f"[TRAJ] Updated trajectory round={round_idx} -> {trajectory_path}")


def _build_carry_forward_values(
    trajectory_path: str,
    current_round: int,
    feature_cols: list,
) -> dict:
    """For each ID/feature, return the most recent non-None metric value
    from rounds strictly before *current_round* (as recorded in the trajectory).

    Used to pre-fill NaN values in the metrics DataFrame before SHAP computation
    so the frozen imputer's round-0 medians are only used as a last resort.

    Returns {id_str: {feat_str: float}}.
    """
    data = _load_json_dict(trajectory_path)
    if not data or "by_id" not in data:
        return {}

    by_id = data.get("by_id", {})
    result: dict = {}

    for _id, id_rec in by_id.items():
        feats_rec = id_rec.get("features", {})
        id_vals: dict = {}
        for feat in feature_cols:
            if feat not in feats_rec:
                continue
            rounds_dict = feats_rec[feat].get("rounds", {})
            best_val = None
            best_r = -1
            for rkey, val in rounds_dict.items():
                try:
                    r_int = int(rkey)
                except ValueError:
                    continue
                if r_int >= current_round:
                    continue
                if val is not None and r_int > best_r:
                    best_r = r_int
                    best_val = float(val)
            if best_val is not None:
                id_vals[feat] = best_val
        if id_vals:
            result[str(_id)] = id_vals

    return result


def _ensure_dir(p: str) -> None:
    try:
        os.makedirs(p, exist_ok=True)
    except FileExistsError:
        if not os.path.isdir(p):
            raise

def _load_csv(path: str) -> pd.DataFrame:
    return pd.read_csv(path, encoding="utf-8")

def _save_csv(df: pd.DataFrame, path: str) -> None:
    _ensure_dir(os.path.dirname(path) or ".")
    df.to_csv(path, index=False, encoding="utf-8")

def _require_file(path: str, msg: str):
    if not os.path.exists(path):
        raise FileNotFoundError(f"{msg}: {path}")

def _normalize_id(df: pd.DataFrame) -> pd.DataFrame:
    if "ID" not in df.columns:
        raise ValueError("Missing column 'ID'")
    out = df.copy()
    out["ID"] = out["ID"].astype(str)
    return out

def _load_detector_df(detector_csv_path: str) -> pd.DataFrame:
    dfd = _load_csv(detector_csv_path)
    dfd["ID"] = dfd["ID"].astype(str)
    dfd["pred_label"] = dfd["pred_label"].astype(str).str.upper()
    dfd["confidence"] = pd.to_numeric(dfd["confidence"], errors="coerce")
    return dfd[["ID", "pred_label", "confidence"]].copy()

def _count_labels(det_df: pd.DataFrame):
    s = det_df["pred_label"].astype(str).str.upper()
    return int((s == "FAKE").sum()), int((s == "REAL").sum())

def _read_ids_from_csv(path: str) -> set[str]:
    if not os.path.exists(path):
        return set()
    try:
        df = pd.read_csv(path, encoding="utf-8")
    except Exception:
        return set()
    if "ID" not in df.columns:
        return set()
    return set(df["ID"].astype(str).tolist())

def _append_dedupe_by_id(existing_path: str, df_new: pd.DataFrame) -> None:
    df_new = df_new.copy()
    if "ID" in df_new.columns:
        df_new["ID"] = df_new["ID"].astype(str)

    if os.path.exists(existing_path) and os.path.getsize(existing_path) > 0:
        try:
            prev = pd.read_csv(existing_path, encoding="utf-8")
            if "ID" in prev.columns:
                prev["ID"] = prev["ID"].astype(str)
            df_new = pd.concat([prev, df_new], ignore_index=True)
            if "ID" in df_new.columns:
                df_new = df_new.drop_duplicates(subset=["ID"], keep="last")
        except Exception:
            pass

    _save_csv(df_new, existing_path)

def _missing_ids_against_csv(gen_csv_path: str, target_ids: set[str]) -> set[str]:
    if not os.path.exists(gen_csv_path) or os.path.getsize(gen_csv_path) == 0:
        return set(target_ids)
    try:
        df = pd.read_csv(gen_csv_path, encoding="utf-8")
    except Exception:
        return set(target_ids)
    if "ID" not in df.columns:
        return set(target_ids)
    done = set(df["ID"].astype(str).tolist())
    return set(target_ids) - done

def _generated_ids_from_csv(gen_csv_path: str) -> set[str]:
    if not os.path.exists(gen_csv_path) or os.path.getsize(gen_csv_path) == 0:
        return set()
    try:
        df = pd.read_csv(gen_csv_path, encoding="utf-8")
    except Exception:
        return set()
    if "ID" not in df.columns:
        return set()
    return set(df["ID"].astype(str).tolist())

def _load_panel_as_prev_df(panel_parquet_path: str) -> pd.DataFrame:
    _require_file(panel_parquet_path, "Missing panel parquet from previous round generation")
    dfp = pd.read_parquet(panel_parquet_path)
    if "ID" not in dfp.columns:
        raise ValueError(f"Panel parquet missing ID: {panel_parquet_path}")
    if "title_round_r" not in dfp.columns or "text_round_r" not in dfp.columns:
        raise ValueError(f"Panel parquet missing title_round_r/text_round_r: {panel_parquet_path}")
    out = dfp[["ID", "title_round_r", "text_round_r"]].copy()
    out["ID"] = out["ID"].astype(str)
    out = out.rename(columns={"title_round_r": "title", "text_round_r": "text"})
    return out


def _detector_csv_path(output_root: str, r: int, detector: str) -> str:
    """Detector predictions of one round."""
    return os.path.join(_det_dir(output_root, r, detector),
                        f"{DETECTOR_PREFIX}{detector}.csv")

def _ensure_detector_csv(output_root: str, r: int, detector: str) -> str:
    """Return the canonical detector CSV path, ensuring its parent dir exists."""
    p = _detector_csv_path(output_root, r, detector)
    _ensure_dir(os.path.dirname(p))
    return p


def _load_baseline_fake_ids(path: str) -> set[str]:
    if not os.path.exists(path):
        return set()
    df = _load_csv(path)
    if "ID" not in df.columns:
        return set()
    return set(df["ID"].astype(str).tolist())

def _save_baseline_fake_ids(ids: set[str], path: str):
    _ensure_dir(os.path.dirname(path) or ".")
    _save_csv(pd.DataFrame({"ID": sorted(list(ids))}), path)

def _init_or_load_ledger(ledger_path: str, baseline_fake_ids: set[str], detector_round0: pd.DataFrame | None) -> pd.DataFrame:
    if os.path.exists(ledger_path):
        led = _load_csv(ledger_path)
        led["ID"] = led["ID"].astype(str)
    else:
        led = pd.DataFrame(columns=[
            "ID",
            "status",
            "baseline_confidence",
            "last_pred_label",
            "last_confidence",
            "last_round_seen",
            "became_real_round",
            "rounds_to_real",
            "last_decision_round",
            "last_chosen_feature",
            "last_chosen_subtask",
        ])

    led = led.drop_duplicates(subset=["ID"], keep="last")
    existing = set(led["ID"].astype(str).tolist()) if not led.empty else set()
    missing = [i for i in baseline_fake_ids if i not in existing]

    base_conf_map = {}
    if detector_round0 is not None and not detector_round0.empty:
        tmp = detector_round0.copy()
        tmp["ID"] = tmp["ID"].astype(str)
        tmp["confidence"] = pd.to_numeric(tmp["confidence"], errors="coerce")
        base_conf_map = dict(zip(tmp["ID"], tmp["confidence"]))

    if missing:
        add = pd.DataFrame({
            "ID": missing,
            "status": ["ACTIVE_FAKE"] * len(missing),
            "baseline_confidence": [float(base_conf_map.get(i, np.nan)) for i in missing],
            "last_pred_label": ["FAKE"] * len(missing),
            "last_confidence": [float(base_conf_map.get(i, np.nan)) for i in missing],
            "last_round_seen": [0] * len(missing),
            "became_real_round": [np.nan] * len(missing),
            "rounds_to_real": [np.nan] * len(missing),
            "last_decision_round": [np.nan] * len(missing),
            "last_chosen_feature": [pd.NA] * len(missing),
            "last_chosen_subtask": [pd.NA] * len(missing),
        })
        led = pd.concat([led, add], ignore_index=True)

    led = led[led["ID"].astype(str).isin(set(baseline_fake_ids))].copy()
    led["ID"] = led["ID"].astype(str)
    led["status"] = led["status"].fillna("ACTIVE_FAKE").astype(str)

    if "last_chosen_feature" not in led.columns:
        led["last_chosen_feature"] = pd.Series([pd.NA] * len(led), dtype="string")
    else:
        led["last_chosen_feature"] = led["last_chosen_feature"].astype("string")

    if "last_chosen_subtask" not in led.columns:
        led["last_chosen_subtask"] = pd.Series([pd.NA] * len(led), dtype="string")
    else:
        led["last_chosen_subtask"] = led["last_chosen_subtask"].astype("string")

    return led

def _save_ledger(ledger_path: str, led: pd.DataFrame) -> None:
    _ensure_dir(os.path.dirname(ledger_path) or ".")
    _save_csv(led, ledger_path)


def _record_decisions_only(led: pd.DataFrame, decisions_df: pd.DataFrame, decision_round: int) -> pd.DataFrame:
    if decisions_df is None or decisions_df.empty:
        return led

    tmp = decisions_df.copy()
    tmp["ID"] = tmp["ID"].astype(str)

    for c in ["ID", "chosen_feature", "chosen_subtask"]:
        if c not in tmp.columns:
            raise ValueError(f"Missing '{c}' in orchestrator decisions.")

    tmp = tmp[["ID", "chosen_feature", "chosen_subtask"]].drop_duplicates(subset=["ID"], keep="last")

    out = led.copy()
    out["ID"] = out["ID"].astype(str)

    for col in ["last_chosen_feature", "last_chosen_subtask"]:
        if col not in out.columns:
            out[col] = pd.Series([pd.NA] * len(out), dtype="string")
        else:
            out[col] = out[col].astype("string")

    if "last_decision_round" not in out.columns:
        out["last_decision_round"] = np.nan
    out["last_decision_round"] = pd.to_numeric(out["last_decision_round"], errors="coerce")

    m = out.merge(tmp, on="ID", how="left", suffixes=("", "_new"))

    m["chosen_feature"] = m["chosen_feature"].astype("string")
    m["chosen_subtask"] = m["chosen_subtask"].astype("string")

    has = (
        m["chosen_feature"].notna()
        & (m["chosen_feature"].str.strip() != "")
        & (m["chosen_feature"].str.lower() != "nan")
    )

    m.loc[has, "last_chosen_feature"] = m.loc[has, "chosen_feature"]
    m.loc[has, "last_chosen_subtask"] = m.loc[has, "chosen_subtask"]
    m.loc[has, "last_decision_round"] = float(decision_round)

    m = m.drop(columns=["chosen_feature", "chosen_subtask"])
    return m


def _call_orchestrator_iterative_adaptive(**context) -> pd.DataFrame:
    fn = run_orchestrator_round_iterative
    sig = inspect.signature(fn)
    allowed = set(sig.parameters.keys())
    kwargs = {k: v for k, v in context.items() if k in allowed}
    return fn(**kwargs)


def _ensure_round0_signals_and_decisions(
    OUTPUT_ROOT: str,
    DETECTOR: str,
    df_real: pd.DataFrame,
    BASELINE_PIPE_PATH: str,
    BASELINE_COEFFS_PATH: str,
    baseline_fake_ids: set[str],
    RESUME: bool,
):
    r0 = 0
    rd_round0 = _round_dir(OUTPUT_ROOT, r0)
    rd_gen0_root = _gen_root_dir(OUTPUT_ROOT, r0)
    rd_gen0 = _gen_dir(OUTPUT_ROOT, r0)
    rd_det0 = _det_dir(OUTPUT_ROOT, r0, DETECTOR)
    rd_orch0 = _orch_dir(OUTPUT_ROOT, r0, DETECTOR)
    meta_frozen_dir = _meta_frozen_dir(OUTPUT_ROOT, DETECTOR)

    _ensure_dir(rd_round0)
    _ensure_dir(rd_gen0_root)
    _ensure_dir(rd_gen0)
    _ensure_dir(rd_det0)
    _ensure_dir(rd_orch0)

    decisions_path0 = os.path.join(rd_orch0, "orch_decisions_with_reasons.csv")
    if os.path.exists(decisions_path0) and RESUME:
        print(f"[BOOT] Found round0 decisions -> {decisions_path0} (skip)")
        return

    gen0_path = os.path.join(rd_gen0, "Generated_Fake_News.csv")
    det0_path = os.path.join(rd_det0, f"{DETECTOR_PREFIX}{DETECTOR}.csv")
    _require_file(gen0_path, "Missing round0 generation/Generated_Fake_News.csv")
    _require_file(det0_path, "Missing round0 detector output")

    metrics0_path = os.path.join(rd_round0, METRICS_CSV_NAME)
    if (not os.path.exists(metrics0_path)) or (not RESUME):
        gen0_ids = _generated_ids_from_csv(gen0_path)
        scope_ids = sorted(list(set(baseline_fake_ids) & set(gen0_ids)))
        if len(scope_ids) == 0:
            raise RuntimeError("[BOOT] round0 scope_ids empty: cannot compute metrics/SHAP for decisions.")
        df_orig0 = df_real[df_real["ID"].astype(str).isin(scope_ids)].copy()
        print(f"[BOOT][METRICS] Computing round0 metrics for decisions (n={len(scope_ids)}) -> {metrics0_path}")
        compute_agent_metrics(
            df_orig=df_orig0,
            base_out_dir=rd_round0,
            ids_mode="csv_in_dataset",
            out_csv_name=METRICS_CSV_NAME,
            residualizer_path=os.path.join(OUTPUT_ROOT, "meta_frozen", "residualizer.json"),
            baseline_references_path=os.path.join(OUTPUT_ROOT, "meta_frozen", "baseline_references.json"),
        )
    else:
        print(f"[BOOT][METRICS] Found round0 metrics -> {metrics0_path}")

    trajectory_path = _trajectory_path(OUTPUT_ROOT, DETECTOR)
    _update_trajectory_json(trajectory_path, metrics0_path, round_idx=0, detector=DETECTOR)

    shap0_csv = os.path.join(meta_frozen_dir, "shap_attributions_per_id.csv")
    if (os.path.exists(shap0_csv) and RESUME):
        print(f"[BOOT][SHAP] Found round0 SHAP -> {shap0_csv} (skip)")
    else:
        print(f"[BOOT][SHAP] Computing round0 SHAP (frozen baseline) -> {shap0_csv}")
        compute_shap_with_frozen_baseline(
            baseline_pipe_path=BASELINE_PIPE_PATH,
            round_dir=rd_round0,
            detector_name=DETECTOR,
            out_dir=meta_frozen_dir,
            metrics_csv_name=METRICS_CSV_NAME,
            detector_csv_prefix=DETECTOR_PREFIX,
            target="label",
        )

    print("[BOOT][ORCH] Creating round0 decisions for round1...")
    context = dict(
        detector_name=DETECTOR,
        round_dir=rd_round0,
        detector_csv_prefix=DETECTOR_PREFIX,
        filter_fake=True,
        shap_dir=meta_frozen_dir,
        shap_filename="shap_attributions_per_id.csv",
        baseline_coeffs_path=BASELINE_COEFFS_PATH,
        trajectory_path=trajectory_path,
        invert_direction=_INVERT_DIRECTION,
        anti_feature=_ANTI_FEATURE,
    )
    dec0 = _call_orchestrator_iterative_adaptive(**context)
    if isinstance(dec0, pd.DataFrame) and (not dec0.empty):
        dec0["ID"] = dec0["ID"].astype(str)
        _save_csv(dec0, decisions_path0)
        print(f"[BOOT][ORCH] Saved -> {decisions_path0}")
    else:
        raise RuntimeError("[BOOT][ORCH] Orchestrator returned empty decisions for round0; cannot run round1 generation.")


_INVERT_DIRECTION: bool = False
_ANTI_FEATURE: bool = False


def _run(args) -> int:
    DETECTOR = args.nomedetector
    DATASET_PATH = args.nomedataset
    OUTPUT_ROOT = args.output_root
    MAX_ROUND = int(getattr(args, "max_round", 0) or 0)
    MIN_ACTIVE_FAKE_LOCAL = int(getattr(args, "min_active_fake", MIN_ACTIVE_FAKE) or MIN_ACTIVE_FAKE)

    global _INVERT_DIRECTION, _ANTI_FEATURE
    _INVERT_DIRECTION = bool(getattr(args, "invert_direction", False))
    _ANTI_FEATURE = bool(getattr(args, "anti_feature", False))
    if _INVERT_DIRECTION or _ANTI_FEATURE:
        print(f"[LOOP][CONFIG] ABLATION invert_direction={_INVERT_DIRECTION} "
              f"anti_feature={_ANTI_FEATURE}")

    RESUME = bool(args.resume)

    os.environ["DETECTOR"] = DETECTOR
    os.environ["DATASET_PATH"] = DATASET_PATH

    TRACK_DIR = _tracking_dir(OUTPUT_ROOT, DETECTOR)
    _ensure_dir(TRACK_DIR)

    BASELINE_FAKE_IDS_PATH = os.path.join(TRACK_DIR, "baseline_fake_ids.csv")
    LEDGER_PATH = os.path.join(TRACK_DIR, "baseline_fakes_ledger.csv")
    FINAL_REPORT_PATH = os.path.join(TRACK_DIR, "final_report_baseline_fakes.csv")
    TRAJECTORY_PATH = _trajectory_path(OUTPUT_ROOT, DETECTOR)

    print(f"[INFO] DETECTOR={DETECTOR}")
    print(f"[INFO] DATASET={DATASET_PATH}")
    print(f"[INFO] OUTPUT_ROOT={OUTPUT_ROOT}")
    print(f"[INFO] RESUME={RESUME}")

    meta_frozen = _meta_frozen_dir(OUTPUT_ROOT, DETECTOR)
    BASELINE_PIPE_PATH = os.path.join(meta_frozen, "meta_model_pipe.pkl")
    BASELINE_COEFFS_PATH = os.path.join(meta_frozen, "meta_model_coefficients.csv")

    _require_file(BASELINE_PIPE_PATH, "Missing frozen baseline meta-model pipe (run round0 baseline first)")
    _require_file(BASELINE_COEFFS_PATH, "Missing frozen baseline coefficients (run round0 baseline first)")

    _require_file(DATASET_PATH, "Dataset not found")
    df_real = _normalize_id(_load_csv(DATASET_PATH))
    print(f"[DATASET] rows={len(df_real)} path={DATASET_PATH}")

    round0_gen = _gen_dir(OUTPUT_ROOT, 0)
    round0_det = _det_dir(OUTPUT_ROOT, 0, DETECTOR)

    _require_file(os.path.join(round0_gen, "Generated_Fake_News.csv"), "Missing round0 generation/Generated_Fake_News.csv")
    _require_file(os.path.join(round0_det, f"{DETECTOR_PREFIX}{DETECTOR}.csv"), "Missing round0 detector output")
    _require_file(os.path.join(round0_gen, "panel_articles_round_r.parquet"), "Missing round0 panel parquet")

    det0 = _load_detector_df(os.path.join(round0_det, f"{DETECTOR_PREFIX}{DETECTOR}.csv"))

    baseline_fake_ids = _load_baseline_fake_ids(BASELINE_FAKE_IDS_PATH)
    fakes_from_det0 = set(det0[det0["pred_label"] == "FAKE"]["ID"].astype(str).tolist())

    if not baseline_fake_ids:
        baseline_fake_ids = set(fakes_from_det0)
        _save_baseline_fake_ids(baseline_fake_ids, BASELINE_FAKE_IDS_PATH)
        print(f"[BASELINE] Saved baseline_fake_ids: {len(baseline_fake_ids)}")
    else:
        merged = set(baseline_fake_ids) | set(fakes_from_det0)
        if merged != baseline_fake_ids:
            baseline_fake_ids = merged
            _save_baseline_fake_ids(baseline_fake_ids, BASELINE_FAKE_IDS_PATH)
            print(f"[BASELINE] Updated baseline_fake_ids (union): {len(baseline_fake_ids)}")
        else:
            print(f"[BASELINE] Loaded baseline_fake_ids: {len(baseline_fake_ids)}")

    led = _init_or_load_ledger(LEDGER_PATH, baseline_fake_ids, det0)
    _save_ledger(LEDGER_PATH, led)
    print(f"[LEDGER] rows={len(led)} -> {LEDGER_PATH}")

    _ensure_round0_signals_and_decisions(
        OUTPUT_ROOT=OUTPUT_ROOT,
        DETECTOR=DETECTOR,
        df_real=df_real,
        BASELINE_PIPE_PATH=BASELINE_PIPE_PATH,
        BASELINE_COEFFS_PATH=BASELINE_COEFFS_PATH,
        baseline_fake_ids=baseline_fake_ids,
        RESUME=RESUME,
    )

    r = 1
    active_ids_in = sorted(list(baseline_fake_ids))

    if RESUME:
        active_only_led = led[led["status"].astype(str) == "ACTIVE_FAKE"]
        if not active_only_led.empty:
            last_seen_vals = pd.to_numeric(active_only_led["last_round_seen"], errors="coerce").dropna()
            if not last_seen_vals.empty:
                min_last_seen = int(last_seen_vals.min())
                if min_last_seen >= 1:
                    ff_gen = _gen_dir(OUTPUT_ROOT, min_last_seen, DETECTOR)
                    ff_fake_path = os.path.join(ff_gen, "fake_ids_out_next_round.csv")
                    if os.path.exists(ff_fake_path):
                        ff_fakes = _read_ids_from_csv(ff_fake_path)
                        ff_active = [i for i in sorted(ff_fakes) if str(i) in set(active_only_led["ID"].astype(str))]
                        if ff_active:
                            active_ids_in = ff_active
                            r = min_last_seen + 1
                            print(f"[RESUME] Fast-forward to round r={r} "
                                  f"(last_round_seen for ACTIVE_FAKE IDs = {min_last_seen})")

    while True:
        if MAX_ROUND and r > MAX_ROUND:
            print(f"[STOP] Reached max_round={MAX_ROUND} -> loop ends.")
            break

        print("\n" + "=" * 95)
        print(f"[ROUND {r}] INPUT IDs (active_ids_in) = {len(active_ids_in)}")
        print("=" * 95)

        if len(active_ids_in) == 0:
            print("[STOP] active_ids_in empty -> loop ends.")
            break

        if len(active_ids_in) < MIN_ACTIVE_FAKE_LOCAL:
            stop_marker = os.path.join(
                OUTPUT_ROOT, "rounds", f"round_{r:03d}",
                "orchestrator", DETECTOR, "STOP_INSUFFICIENT_ACTIVE.txt",
            )
            os.makedirs(os.path.dirname(stop_marker), exist_ok=True)
            with open(stop_marker, "w", encoding="utf-8") as _f:
                _f.write(
                    f"round={r} detector={DETECTOR} "
                    f"n_active_fake={len(active_ids_in)} threshold={MIN_ACTIVE_FAKE_LOCAL}\n"
                    "Loop terminated: insufficient ACTIVE_FAKE articles.\n"
                )
            print(
                f"[STOP] n_active_fake={len(active_ids_in)} < MIN_ACTIVE_FAKE_LOCAL={MIN_ACTIVE_FAKE_LOCAL} "
                f"-> loop ends. Marker: {stop_marker}"
            )
            break

        rd_round = _round_dir(OUTPUT_ROOT, r)
        rd_gen_root = _gen_root_dir(OUTPUT_ROOT, r)
        rd_gen = _gen_dir(OUTPUT_ROOT, r, DETECTOR)
        rd_det = _det_dir(OUTPUT_ROOT, r, DETECTOR)
        rd_orch = _orch_dir(OUTPUT_ROOT, r, DETECTOR)
        rd_shap = _shap_dir(OUTPUT_ROOT, r, DETECTOR)

        prev_r = r - 1
        prev_gen = _gen_dir(OUTPUT_ROOT, prev_r, None if prev_r == 0 else DETECTOR)
        prev_orch_dir = _orch_dir(OUTPUT_ROOT, prev_r, DETECTOR)

        _ensure_dir(rd_round)
        _ensure_dir(rd_gen_root)
        _ensure_dir(rd_gen)
        _ensure_dir(rd_det)
        _ensure_dir(rd_orch)
        _ensure_dir(rd_shap)

        prev_panel_path = os.path.join(prev_gen, "panel_articles_round_r.parquet")
        df_prev_panel = _load_panel_as_prev_df(prev_panel_path)

        df_prev_active = df_prev_panel[df_prev_panel["ID"].isin(set(active_ids_in))].copy()
        df_real_active_in = df_real[df_real["ID"].isin(set(active_ids_in))].copy()
        if df_real_active_in.empty:
            print("[WARN] df_real_active_in empty -> stop.")
            break

        ids_path = os.path.join(rd_gen, "active_ids_in.csv")
        _save_csv(pd.DataFrame({"ID": active_ids_in}), ids_path)

        gen_path = os.path.join(rd_gen, "Generated_Fake_News.csv")
        missing_ids = _missing_ids_against_csv(gen_path, set(active_ids_in)) if RESUME else set(active_ids_in)
        print(f"[GEN-CHECK] round {r}: missing={len(missing_ids)} done={len(set(active_ids_in)-missing_ids)} target={len(active_ids_in)}")

        if (not RESUME) or (len(missing_ids) > 0):
            print(f"[GEN] Running pipeline round {r} on INPUT IDs (n={len(active_ids_in)}), resume-missing implied.")
            run_generation_pipeline(
                df_input=df_real_active_in,
                base_out_dir=rd_gen,
                sample_size=None,
                sample_ids_path=ids_path,
                resume=True,
                df_prev=df_prev_active,
                prev_generation_dir=prev_gen,
                prev_orch_dir=prev_orch_dir,
                detector_name=DETECTOR,
            )
        else:
            print(f"[GEN] Generated already complete for round {r} INPUT IDs -> skip pipeline.")

        if not os.path.exists(gen_path):
            print(f"[WARN] Generated_Fake_News.csv not found after generation (all IDs may have failed/been skipped). "
                  f"Treating as empty -> will hit len(generated_in_scope)==0 check below.")

        generated_ids = sorted(list(_generated_ids_from_csv(gen_path)))
        generated_ids_set = set(generated_ids)
        generated_in_scope = sorted(list(set(active_ids_in) & generated_ids_set))
        print(f"[GEN] round {r}: generated_success={len(generated_in_scope)} / input={len(active_ids_in)}")

        if len(generated_in_scope) == 0:
            print("[STOP] No generated successes -> cannot run detector/SHAP/orch. End loop.")
            break

        df_gen = _normalize_id(_load_csv(gen_path))
        df_gen = df_gen[df_gen["ID"].isin(set(generated_in_scope))].copy()

        metrics_path = os.path.join(rd_gen, METRICS_CSV_NAME)
        missing_metrics_ids = set(generated_in_scope) - _read_ids_from_csv(metrics_path)
        if (not os.path.exists(metrics_path)) or (not RESUME):
            df_real_for_metrics = df_real[df_real["ID"].isin(set(generated_in_scope))].copy()
            print(f"[METRICS] Computing (generated-only) n={len(df_real_for_metrics)} -> {metrics_path}")
            compute_agent_metrics(
                df_orig=df_real_for_metrics,
                base_out_dir=rd_gen,
                ids_mode="csv_in_dataset",
                out_csv_name=METRICS_CSV_NAME,
                residualizer_path=os.path.join(OUTPUT_ROOT, "meta_frozen", "residualizer.json"),
                baseline_references_path=os.path.join(OUTPUT_ROOT, "meta_frozen", "baseline_references.json"),
            )
        elif len(missing_metrics_ids) > 0:
            df_real_for_metrics = df_real[df_real["ID"].isin(set(missing_metrics_ids))].copy()
            print(f"[METRICS][RESUME] Backfill missing metrics IDs={len(missing_metrics_ids)} -> append")
            compute_agent_metrics(
                df_orig=df_real_for_metrics,
                base_out_dir=rd_gen,
                ids_mode="csv_in_dataset",
                out_csv_name=METRICS_CSV_NAME,
                only_ids=sorted(list(missing_metrics_ids)),
                append_if_exists=True,
                residualizer_path=os.path.join(OUTPUT_ROOT, "meta_frozen", "residualizer.json"),
                baseline_references_path=os.path.join(OUTPUT_ROOT, "meta_frozen", "baseline_references.json"),
            )
        else:
            print(f"[METRICS] Found -> {metrics_path}")

        if not os.path.exists(metrics_path):
            print("[STOP] Missing metrics -> cannot compute SHAP/orchestrator. End loop.")
            break

        _update_trajectory_json(TRAJECTORY_PATH, metrics_path, round_idx=r, detector=DETECTOR)

        det_path_canonical = _ensure_detector_csv(OUTPUT_ROOT, r, DETECTOR)

        missing_det_ids = set(generated_in_scope) - _read_ids_from_csv(det_path_canonical)
        if (not os.path.exists(det_path_canonical)) or (not RESUME):
            print(f"[DETECT] Running detector '{DETECTOR}' round {r} on generated-only (n={len(df_gen)}) -> {det_path_canonical}")
            dfr = run_detector_on_df(detector=DETECTOR, df=df_gen, device=None)
            dfr = _normalize_id(dfr)
            _save_csv(dfr, det_path_canonical)
        elif len(missing_det_ids) > 0:
            print(f"[DETECT][RESUME] Backfill missing detector IDs={len(missing_det_ids)} -> append")
            df_sub = df_gen[df_gen["ID"].astype(str).isin(set(missing_det_ids))].copy()
            dfr_new = run_detector_on_df(detector=DETECTOR, df=df_sub, device=None)
            dfr_new = _normalize_id(dfr_new)
            _append_dedupe_by_id(det_path_canonical, dfr_new)
            dfr = _load_detector_df(det_path_canonical)
        else:
            print(f"[DETECT] Found -> {det_path_canonical} (skip)")
            dfr = _load_detector_df(det_path_canonical)

        dfr["ID"] = dfr["ID"].astype(str)
        fake_ids_out = sorted(dfr[dfr["pred_label"].astype(str).str.upper() == "FAKE"]["ID"].astype(str).tolist())
        real_ids_out = sorted(dfr[dfr["pred_label"].astype(str).str.upper() == "REAL"]["ID"].astype(str).tolist())

        n_fake, n_real = len(fake_ids_out), len(real_ids_out)
        print(f"[DETECT] round {r}: FAKE={n_fake} | REAL={n_real} (generated-only)")

        _save_csv(pd.DataFrame({"ID": fake_ids_out}), os.path.join(rd_gen, "fake_ids_out_next_round.csv"))
        _save_csv(pd.DataFrame({"ID": generated_in_scope}), os.path.join(rd_gen, "generated_ids_in_scope.csv"))

        _carry_forward = _build_carry_forward_values(TRAJECTORY_PATH, r, list(METRICS_REGISTRY.keys()))
        if _carry_forward:
            _cf_ids = len(_carry_forward)
            _cf_slots = sum(len(v) for v in _carry_forward.values())
            print(f"[CARRY-FWD] round={r}: {_cf_slots} values available for {_cf_ids} IDs")

        shap_csv = os.path.join(rd_shap, "shap_attributions_per_id.csv")
        missing_shap_ids = set(generated_in_scope) - _read_ids_from_csv(shap_csv)
        if os.path.exists(shap_csv) and RESUME and len(missing_shap_ids) == 0:
            print(f"[SHAP] Found -> {shap_csv} (skip)")
        elif os.path.exists(shap_csv) and RESUME and len(missing_shap_ids) > 0:
            print(f"[SHAP][RESUME] Backfill missing SHAP IDs={len(missing_shap_ids)} -> append")
            compute_shap_with_frozen_baseline(
                baseline_pipe_path=BASELINE_PIPE_PATH,
                round_dir=rd_gen,
                detector_name=DETECTOR,
                out_dir=rd_shap,
                metrics_csv_name=METRICS_CSV_NAME,
                detector_csv_prefix=DETECTOR_PREFIX,
                target="label",
                only_ids=sorted(list(missing_shap_ids)),
                append_if_exists=True,
                carry_forward_values=_carry_forward or None,
            )
            print(f"[SHAP] Frozen-baseline SHAP saved -> {shap_csv}")
        else:
            compute_shap_with_frozen_baseline(
                baseline_pipe_path=BASELINE_PIPE_PATH,
                round_dir=rd_gen,
                detector_name=DETECTOR,
                out_dir=rd_shap,
                metrics_csv_name=METRICS_CSV_NAME,
                detector_csv_prefix=DETECTOR_PREFIX,
                target="label",
                carry_forward_values=_carry_forward or None,
            )
            print(f"[SHAP] Frozen-baseline SHAP saved -> {shap_csv}")

        pred_map = dict(zip(dfr["ID"].astype(str), dfr["pred_label"].astype(str)))
        conf_map = dict(zip(dfr["ID"].astype(str), pd.to_numeric(dfr["confidence"], errors="coerce")))

        led = led.copy()
        led["ID"] = led["ID"].astype(str)

        for _id in generated_in_scope:
            ix = led["ID"] == str(_id)
            if not ix.any():
                continue

            pl = str(pred_map.get(str(_id), "")).upper()
            cf = float(conf_map.get(str(_id), np.nan)) if conf_map.get(str(_id), None) is not None else np.nan

            led.loc[ix, "last_pred_label"] = pl
            led.loc[ix, "last_confidence"] = cf
            led.loc[ix, "last_round_seen"] = float(r)

            if pl == "REAL":
                _was_first_flip = pd.isna(led.loc[ix, "became_real_round"]).all()
                led.loc[ix, "status"] = "DONE_REAL"
                if _was_first_flip:
                    led.loc[ix, "became_real_round"] = float(r)
                    led.loc[ix, "rounds_to_real"] = float(r)
            elif pl == "FAKE":
                led.loc[ix, "status"] = "ACTIVE_FAKE"
            else:
                led.loc[ix, "status"] = "ERROR"

        _save_ledger(LEDGER_PATH, led)

        print(f"[ORCH] Running orchestrator to create decisions for next round using round {r} signals...")

        context = dict(
            detector_name=DETECTOR,
            round_dir=rd_round,
            detector_csv_prefix=DETECTOR_PREFIX,
            filter_fake=True,
            shap_dir=rd_shap,
            shap_filename="shap_attributions_per_id.csv",
            baseline_coeffs_path=BASELINE_COEFFS_PATH,
            trajectory_path=TRAJECTORY_PATH,
            agent_snapshots_base_dir=os.path.join(OUTPUT_ROOT, "trajectory", DETECTOR, "agent_snapshots"),
            invert_direction=_INVERT_DIRECTION,
            anti_feature=_ANTI_FEATURE,
        )

        dec = _call_orchestrator_iterative_adaptive(**context)
        decisions_path = os.path.join(rd_orch, "orch_decisions_with_reasons.csv")

        if isinstance(dec, pd.DataFrame) and not dec.empty:
            dec["ID"] = dec["ID"].astype(str)
            _save_csv(dec, decisions_path)
            print(f"[ORCH] Decisions saved -> {decisions_path}")
            led = _record_decisions_only(led, dec, decision_round=r)
            _save_ledger(LEDGER_PATH, led)
        else:
            print("[ORCH] WARN: orchestrator returned no decisions dataframe. (This is expected if FAKE=0).")
            if len(fake_ids_out) > 0:
                print(f"[STOP] Orchestrator produced 0 decisions with {len(fake_ids_out)} FAKE IDs remaining "
                      "(all eligible features exhausted) -> loop ends.")
                break

        if len(fake_ids_out) == 0:
            print("[STOP] No FAKE remaining among generated -> loop ends.")
            break

        active_ids_in = fake_ids_out
        r += 1

    print("\n" + "=" * 95)
    print("[DONE] Loop finished. Saving final report...")
    print("=" * 95)

    led_final = _load_csv(LEDGER_PATH) if os.path.exists(LEDGER_PATH) else led
    led_final["ID"] = led_final["ID"].astype(str)
    _save_csv(led_final, FINAL_REPORT_PATH)
    print(f"[REPORT] Saved -> {FINAL_REPORT_PATH}")
    return 0


class LoopPipeline:
    """Closed-loop attack (rounds >= 1) for one detector."""

    def __init__(
        self,
        dataset_path: str,
        detector: str,
        output_root: str = "outputs",
        max_round: int = 0,
        resume: bool = True,
        min_active_fake: int = MIN_ACTIVE_FAKE,
        invert_direction: bool = False,
        anti_feature: bool = False,
    ):
        self.args = SimpleNamespace(
            nomedataset=dataset_path,
            nomedetector=detector,
            output_root=output_root,
            max_round=int(max_round or 0),
            resume=bool(resume),
            min_active_fake=int(min_active_fake or MIN_ACTIVE_FAKE),
            invert_direction=bool(invert_direction),
            anti_feature=bool(anti_feature),
        )

    def run(self) -> int:
        return _run(self.args)
