"""Isolation Forest anomaly model for OS Doctor — validated Linux per-workload training."""
import argparse
import hashlib
import json
import os
import sqlite3
import sys
import threading
import time

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.ensemble import IsolationForest

from config import OS_DOCTOR_DB_PATH, OS_DOCTOR_MODELS_DIR, WORKLOADS
from os_doctor.featuring import (
    CONTINUOUS_LINUX_FEATURES,
    ML_FEATURES,
    PROC_ML_FEATURES,
    fit_and_save_scaler,
)

MIN_TRAINING_ROWS = 256
MANIFEST_FILENAME = "manifest.json"
MANIFEST_SCHEMA_VERSION = 1
MANIFEST_FORMAT = "cognios.os_doctor.forest_manifest"
FOREST_JSON_SCHEMA_VERSION = 1
FOREST_JSON_FORMAT = "cognios.os_doctor.isolation_forest"

_MANIFEST_LOCK = threading.Lock()


def _atomic_write_text(target_path: str, text: str) -> None:
    parent = os.path.dirname(os.path.abspath(target_path))
    if parent:
        os.makedirs(parent, exist_ok=True)
    tmp_path = f"{target_path}.tmp.{os.getpid()}.{threading.get_ident()}.{time.time_ns()}"
    try:
        with open(tmp_path, "w", encoding="utf-8") as fh:
            fh.write(text)
            fh.flush()
        os.replace(tmp_path, target_path)
    finally:
        if os.path.exists(tmp_path):
            try:
                os.remove(tmp_path)
            except OSError:
                pass


def _atomic_joblib_dump(obj, target_path: str) -> None:
    parent = os.path.dirname(os.path.abspath(target_path))
    if parent:
        os.makedirs(parent, exist_ok=True)
    tmp_path = f"{target_path}.tmp.{os.getpid()}.{threading.get_ident()}.{time.time_ns()}"
    try:
        joblib.dump(obj, tmp_path)
        os.replace(tmp_path, target_path)
    finally:
        if os.path.exists(tmp_path):
            try:
                os.remove(tmp_path)
            except OSError:
                pass


def extract_isolation_forest_tables(model: IsolationForest) -> dict:
    """Extract padded flat tree arrays matching sklearn IsolationForest leaf traversal."""
    from sklearn.ensemble._iforest import _average_path_length

    estimators = getattr(model, "estimators_", None) or []
    n_trees = len(estimators)
    if n_trees == 0:
        raise ValueError("Cannot extract tables from an unfitted IsolationForest.")

    avg_max_samples = float(_average_path_length([model._max_samples])[0])
    denom = float(n_trees) * avg_max_samples
    max_nodes = max(t.tree_.node_count for t in estimators)
    max_depth = max(t.tree_.max_depth for t in estimators)
    n_features_in = int(getattr(model, "n_features_in_", 0))

    c_left = np.zeros((n_trees, max_nodes), dtype=np.intp)
    c_right = np.zeros((n_trees, max_nodes), dtype=np.intp)
    t_feat = np.full((n_trees, max_nodes), -2, dtype=np.intp)
    t_thresh = np.zeros((n_trees, max_nodes), dtype=np.float64)
    t_contrib = np.zeros((n_trees, max_nodes), dtype=np.float64)
    node_counts: list[int] = []

    for i, (est, feats) in enumerate(zip(estimators, model.estimators_features_)):
        tr = est.tree_
        nc = int(tr.node_count)
        node_counts.append(nc)
        c_left[i, :nc] = tr.children_left
        c_right[i, :nc] = tr.children_right
        raw_f = tr.feature
        t_feat[i, :nc] = np.where(raw_f >= 0, feats[np.maximum(raw_f, 0)], -2)
        t_thresh[i, :nc] = tr.threshold
        t_contrib[i, :nc] = (
            model._decision_path_lengths[i] + model._average_path_length_per_tree[i] - 1.0
        )

    return {
        "n_trees": n_trees,
        "max_nodes": max_nodes,
        "max_depth": max_depth,
        "n_features_in": n_features_in,
        "max_samples": int(getattr(model, "max_samples_", MIN_TRAINING_ROWS)),
        "contamination": float(getattr(model, "contamination", 0.002)),
        "denom": denom,
        "offset": float(getattr(model, "offset_", -0.5)),
        "model_threshold": float(getattr(model, "threshold_", 0.0)),
        "c_left": c_left,
        "c_right": c_right,
        "t_feat": t_feat,
        "t_thresh": t_thresh,
        "t_contrib": t_contrib,
        "node_counts": node_counts,
    }


def export_forest_json(model: IsolationForest, json_path: str) -> str:
    """Serialize a fitted IsolationForest cleanly to portable JSON for Rust/NumPy scoring."""
    tables = extract_isolation_forest_tables(model)
    trees_payload = []
    for i, nc in enumerate(tables["node_counts"]):
        trees_payload.append({
            "cl": tables["c_left"][i, :nc].tolist(),
            "cr": tables["c_right"][i, :nc].tolist(),
            "f": tables["t_feat"][i, :nc].tolist(),
            "t": tables["t_thresh"][i, :nc].tolist(),
            "c": tables["t_contrib"][i, :nc].tolist(),
        })

    payload = {
        "schema_version": FOREST_JSON_SCHEMA_VERSION,
        "format": FOREST_JSON_FORMAT,
        "sklearn_version": str(sklearn.__version__),
        "n_trees": tables["n_trees"],
        "max_nodes": tables["max_nodes"],
        "max_depth": tables["max_depth"],
        "n_features_in": tables["n_features_in"],
        "max_samples": tables["max_samples"],
        "contamination": tables["contamination"],
        "denom": tables["denom"],
        "offset": tables["offset"],
        "model_threshold": tables["model_threshold"],
        "trees": trees_payload,
    }
    _atomic_write_text(json_path, json.dumps(payload, separators=(",", ":")))
    return json_path


def _compute_file_sha256(path: str) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            digest.update(chunk)
    return digest.hexdigest()


def write_forest_manifest_entry(
    *,
    model_path: str,
    scaler_path: str,
    workload_id: int,
    workload_name: str,
    model: IsolationForest,
    json_path: str | None = None,
) -> str:
    """Create or update manifest.json alongside exported IsolationForest joblib files."""
    models_dir = os.path.dirname(os.path.abspath(model_path))
    os.makedirs(models_dir, exist_ok=True)
    manifest_path = os.path.join(models_dir, MANIFEST_FILENAME)

    with _MANIFEST_LOCK:
        existing: dict = {}
        if os.path.exists(manifest_path):
            try:
                with open(manifest_path, "r", encoding="utf-8") as fh:
                    loaded = json.load(fh)
                if isinstance(loaded, dict):
                    existing = loaded
            except (OSError, json.JSONDecodeError):
                existing = {}

        models_map = existing.get("models")
        if not isinstance(models_map, dict):
            models_map = {}

        resolved_json_path = json_path
        if resolved_json_path is None:
            candidate = os.path.splitext(model_path)[0] + ".json"
            if os.path.exists(candidate):
                resolved_json_path = candidate

        model_file = os.path.basename(model_path)
        entry = {
            "workload_id": int(workload_id),
            "workload_name": str(workload_name),
            "model_file": model_file,
            "scaler_file": os.path.basename(scaler_path),
            "sklearn_version": str(sklearn.__version__),
            "joblib_version": str(joblib.__version__),
            "n_features_in": int(getattr(model, "n_features_in_", len(ML_FEATURES))),
            "feature_names": list(ML_FEATURES),
            "n_estimators": int(getattr(model, "n_estimators", 100)),
            "max_samples": int(getattr(model, "max_samples_", MIN_TRAINING_ROWS)),
            "contamination": float(getattr(model, "contamination", 0.002)),
            "offset": float(getattr(model, "offset_", 0.0)),
            "threshold": float(getattr(model, "threshold_", 0.0)),
            "sha256": _compute_file_sha256(model_path),
        }
        if resolved_json_path and os.path.exists(resolved_json_path):
            entry["json_file"] = os.path.basename(resolved_json_path)
            entry["json_sha256"] = _compute_file_sha256(resolved_json_path)
        models_map[model_file] = entry

        manifest_payload = {
            "schema_version": MANIFEST_SCHEMA_VERSION,
            "format": MANIFEST_FORMAT,
            "sklearn_version": str(sklearn.__version__),
            "joblib_version": str(joblib.__version__),
            "feature_names": list(ML_FEATURES),
            "models": models_map,
        }
        _atomic_write_text(manifest_path, json.dumps(manifest_payload, indent=2))
    return manifest_path


def count_feature_splits(model: IsolationForest) -> dict[str, int]:
    """Count total decision tree split nodes per feature in ML_FEATURES order."""
    splits = np.zeros(len(ML_FEATURES), dtype=int)
    for estimator, est_features in zip(model.estimators_, model.estimators_features_):
        for tree_feat_idx in estimator.tree_.feature:
            if tree_feat_idx >= 0:
                splits[est_features[tree_feat_idx]] += 1
    return {ML_FEATURES[i]: int(splits[i]) for i in range(len(ML_FEATURES))}


def fit_and_export_from_dataframe(
    workload_id: int,
    raw_df: pd.DataFrame,
    *,
    model_path: str,
    scaler_path: str,
    workload_name: str | None = None,
    min_rows: int = MIN_TRAINING_ROWS,
):
    """
    Validate a Linux feature DataFrame (>= min_rows, zero NULL /proc columns),
    fit RobustScaler + IsolationForest, and atomically export `.joblib`, `.json`,
    `scaler_*.json`, and `manifest.json`.
    """
    if sys.platform != "linux":
        raise RuntimeError(
            f"Refusing to export OS Doctor model on '{sys.platform}': "
            "Linux (/proc + PSI telemetry) is required."
        )

    if workload_id not in WORKLOADS:
        raise ValueError(f"Unknown workload_id {workload_id}. Must be 0-3.")

    name = workload_name or WORKLOADS[workload_id]["name"]
    missing_cols = [col for col in ML_FEATURES if col not in raw_df.columns]
    if missing_cols:
        raise ValueError(
            f"Refusing to export model for '{name}': missing feature column(s): "
            f"{', '.join(missing_cols)}"
        )

    # Select the 24 features BY NAME without filling NULLs so missing /proc columns are caught.
    df = raw_df[ML_FEATURES].apply(pd.to_numeric, errors="coerce")

    null_proc_cols = [col for col in PROC_ML_FEATURES if df[col].isna().any()]
    if null_proc_cols:
        raise ValueError(
            f"Refusing to export model for '{name}': Linux /proc column(s) read NULL/NaN: "
            f"{', '.join(null_proc_cols)}"
        )

    other_null_cols = [col for col in ML_FEATURES if df[col].isna().any()]
    if other_null_cols:
        raise ValueError(
            f"Refusing to export model for '{name}': feature column(s) contain NULL/NaN: "
            f"{', '.join(other_null_cols)}"
        )

    required_rows = max(MIN_TRAINING_ROWS, int(min_rows))
    if len(df) < required_rows:
        raise ValueError(
            f"Refusing to export model for '{name}': requires at least {required_rows} "
            f"Linux training rows, got {len(df)}."
        )

    constant_continuous = [col for col in CONTINUOUS_LINUX_FEATURES if df[col].nunique() <= 1]
    if constant_continuous:
        print(
            "Warning: continuous Linux features had zero variance in training data:\n  "
            + ", ".join(constant_continuous)
        )

    # Scaling: RobustScaler, fitted and saved per workload only after all validation passes.
    scaler, scaled_df = fit_and_save_scaler(df, scaler_path=scaler_path)

    # Hyperparameters: 256-row subsample depth across all 24 features so every continuous
    # Linux feature participates in random isolation splits without false-positive tail spam.
    model = IsolationForest(
        n_estimators=100,
        contamination=0.002,
        max_samples=MIN_TRAINING_ROWS,
        random_state=42,
        max_features=1.0,
    )
    model.fit(scaled_df.values)

    scaler.threshold_ = float(getattr(model, "threshold_", 0.0))
    scaler.offset_ = float(getattr(model, "offset_", 0.0))
    scaler.save_json(scaler_path)

    legacy_scaler_joblib = os.path.splitext(scaler_path)[0] + ".joblib"
    if legacy_scaler_joblib != scaler_path and os.path.exists(legacy_scaler_joblib):
        os.remove(legacy_scaler_joblib)

    _atomic_joblib_dump(model, model_path)
    target_json_path = os.path.splitext(model_path)[0] + ".json"
    export_forest_json(model, target_json_path)
    manifest_path = write_forest_manifest_entry(
        model_path=model_path,
        scaler_path=scaler_path,
        workload_id=workload_id,
        workload_name=name,
        model=model,
        json_path=target_json_path,
    )
    print(
        f"[{name}] Model saved to {model_path}. "
        f"Scaler saved to {scaler_path}. Manifest updated at {manifest_path}."
    )
    return model, scaler


def train_isolation_forest_model(
    workload_id: int,
    os_doctor_db_path: str = OS_DOCTOR_DB_PATH,
    model_path: str | None = None,
    scaler_path: str | None = None,
):
    """
    Train and export an Isolation Forest + RobustScaler baseline for a workload.

    Blocks model and scaler export when:
      1. sys.platform != "linux"
      2. len(df) < 256
      3. Any Linux /proc feature column in df contains NULL / NaN values
    """
    if sys.platform != "linux":
        raise RuntimeError(
            f"Refusing to export OS Doctor model on '{sys.platform}': "
            "Linux (/proc + PSI telemetry) is required."
        )

    if workload_id not in WORKLOADS:
        raise ValueError(f"Unknown workload_id {workload_id}. Must be 0-3.")

    workload = WORKLOADS[workload_id]
    table_name = workload["table"]
    target_model_path = model_path or workload["model_path"]
    target_scaler_path = scaler_path or workload["scaler_path"]
    name = workload["name"]

    print(f"Training Isolation Forest for workload '{name}' from table '{table_name}'...")

    conn = sqlite3.connect(os_doctor_db_path)
    try:
        tbl_exists = conn.execute(
            "SELECT 1 FROM sqlite_master WHERE type='table' AND name=?",
            (table_name,),
        ).fetchone()
        if not tbl_exists:
            raise ValueError(f"Table '{table_name}' not found in '{os_doctor_db_path}'.")
        raw_table_df = pd.read_sql_query(f'SELECT * FROM "{table_name}"', conn)
    finally:
        conn.close()

    return fit_and_export_from_dataframe(
        workload_id,
        raw_table_df,
        model_path=target_model_path,
        scaler_path=target_scaler_path,
        workload_name=name,
    )


def train_all_workloads(os_doctor_db_path: str = OS_DOCTOR_DB_PATH) -> dict[int, tuple]:
    """Train a separate Isolation Forest + RobustScaler for every workload in WORKLOADS[0..3]."""
    if sys.platform != "linux":
        raise RuntimeError(
            f"Refusing to train OS Doctor workloads on '{sys.platform}': Linux is required."
        )

    trained = {}
    for wid in sorted(WORKLOADS):
        workload = WORKLOADS[wid]
        table_name = workload["table"]
        conn = sqlite3.connect(os_doctor_db_path)
        try:
            tbl_exists = conn.execute(
                "SELECT 1 FROM sqlite_master WHERE type='table' AND name=?",
                (table_name,),
            ).fetchone()
            if not tbl_exists:
                print(f"[{workload['name']}] Table '{table_name}' not found. Skipping.")
                continue
            row_count = conn.execute(f'SELECT COUNT(*) FROM "{table_name}"').fetchone()[0]
        finally:
            conn.close()

        if row_count == 0:
            print(f"[{workload['name']}] Table '{table_name}' is empty. Skipping.")
            continue

        trained[wid] = train_isolation_forest_model(wid, os_doctor_db_path=os_doctor_db_path)

    return trained


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train validated Linux Isolation Forest baselines.")
    parser.add_argument(
        "--seed-linux-baselines",
        action="store_true",
        help="Seed multi-tier Linux training tables before fitting all 4 workload models.",
    )
    parser.add_argument(
        "--rows-per-workload",
        type=int,
        default=512,
        help="Training rows per workload when seeding (default: 512, min: 256).",
    )
    args = parser.parse_args()

    if args.seed_linux_baselines:
        from os_doctor.os_doctor_db import seed_linux_baseline_tables

        seed_linux_baseline_tables(rows_per_workload=args.rows_per_workload)

    train_all_workloads()
