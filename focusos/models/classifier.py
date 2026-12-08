"""
FocusOS 7-Class XGBoost Workload Classifier
Trains and serves direct supervised XGBoost classification on the 22-feature
system telemetry vector, exposing WorkloadPredictor and predict_live_workload
for live hybrid (ML + Rule Engine) inference across all 7 workload classes:
  IDLE · CODING · BROWSING · VIDEO_CALL · COMPILATION · GAMING · MEDIA_PROCESSING

Preprocessing parameters (StandardScaler mean/scale/var, LabelEncoder classes,
and feature column ordering) are persisted in a single versioned JSON manifest
(`preprocessor.json`) alongside `xgboost_model.json`.
"""

from __future__ import annotations

import json
import os
import shutil
import threading

import numpy as np
import pandas as pd
import xgboost as xgb

# ──────────────────────────────────────────────────────────────────────
# Path Configuration
# ──────────────────────────────────────────────────────────────────────
CURRENT_FILE = os.path.abspath(__file__)
PROJECT_DIR = os.path.dirname(CURRENT_FILE)
FOCUSOS_DIR = os.path.dirname(PROJECT_DIR)
REPO_ROOT = os.path.dirname(FOCUSOS_DIR)
MODELS_DIR = os.path.join(PROJECT_DIR, "models_saved")
PREPROCESSOR_FILENAME = "preprocessor.json"
PREPROCESSOR_SCHEMA_VERSION = 1
PREPROCESSOR_FORMAT = "cognios.focusos.preprocessor"

_CANDIDATE_DATASET_PATHS = [
    os.path.join(REPO_ROOT, "collectors", "focusos_training_data_v5.csv"),
    os.path.join(REPO_ROOT, "focusos_training_data_v5.csv"),
    os.path.join(REPO_ROOT, "focusos_training_data_ideapad.csv"),
    os.path.join(PROJECT_DIR, "focusos_training_data_v5.csv"),
    os.path.join(MODELS_DIR, "focusos_training_data_v5.csv"),
]
DATASET_PATH = next(
    (p for p in _CANDIDATE_DATASET_PATHS if os.path.exists(p)),
    _CANDIDATE_DATASET_PATHS[0],
)

# ──────────────────────────────────────────────────────────────────────
# Full 22-Feature Schema (aligned with feature_engineer.py & focusos_training_data_v5.csv)
# ──────────────────────────────────────────────────────────────────────
FEATURE_COLUMNS = [
    "cpu_mean",
    "cpu_max",
    "cpu_variance",
    "ram_mean",
    "ram_growth_rate",
    "swap_percent",
    "network_mean",
    "network_symmetry",
    "net_variance",
    "udp_tcp_ratio",
    "disk_io_mean",
    "process_count_mean",
    "thread_count_mean",
    "load_avg",
    "ctx_switches_per_core",
    "cpu_user_system_ratio",
    "psi_cpu_some",
    "psi_mem_some",
    "psi_io_some",
    "vscode_active",
    "browser_active",
    "compiler_active",
]

_COLUMN_ALIASES = {
    "net_symmetry_ratio": "network_symmetry",
    "udp_tcp_socket_ratio": "udp_tcp_ratio",
    "load_1m_per_core": "load_avg",
}

EXPECTED_CLASSES = {
    "IDLE",
    "CODING",
    "BROWSING",
    "VIDEO_CALL",
    "COMPILATION",
    "GAMING",
    "MEDIA_PROCESSING",
}

_LABEL_ALIASES = {
    "COMPILING": "COMPILATION",
    "VIDEO CALL": "VIDEO_CALL",
    "VIDEOCALL": "VIDEO_CALL",
    "MEDIA PROCESSING": "MEDIA_PROCESSING",
    "MEDIAPROCESSING": "MEDIA_PROCESSING",
}


def normalize_workload_label(label: str) -> str:
    """Normalize any workload label string to the canonical 7-class uppercase taxonomy."""
    cleaned = str(label or "IDLE").strip().upper()
    if cleaned in _LABEL_ALIASES:
        return _LABEL_ALIASES[cleaned]
    cleaned = cleaned.replace(" ", "_").replace("-", "_")
    return _LABEL_ALIASES.get(cleaned, cleaned)


class JsonStandardScaler:
    """Portable JSON-backed StandardScaler replacement (pure NumPy, zero pickle dependency)."""

    def __init__(
        self,
        mean: list[float],
        scale: list[float],
        var: list[float] | None = None,
        feature_columns: list[str] | None = None,
    ):
        self.mean_ = np.asarray(mean, dtype=np.float64)
        self.scale_ = np.asarray(scale, dtype=np.float64)
        self.var_ = np.asarray(var, dtype=np.float64) if var is not None else (self.scale_ ** 2)
        self.n_features_in_ = int(len(self.mean_))
        if len(self.scale_) != self.n_features_in_:
            raise ValueError(
                f"Scaler scale length ({len(self.scale_)}) != mean length ({self.n_features_in_})."
            )
        if feature_columns is not None:
            if len(feature_columns) != self.n_features_in_:
                raise ValueError(
                    f"feature_columns length ({len(feature_columns)}) != scaler features ({self.n_features_in_})."
                )
            self.feature_names_in_ = np.asarray(feature_columns, dtype=object)

    def transform(self, X) -> np.ndarray:
        arr = X.to_numpy(dtype=np.float64) if hasattr(X, "to_numpy") else np.asarray(X, dtype=np.float64)
        safe_scale = np.where(self.scale_ == 0.0, 1.0, self.scale_)
        return (arr - self.mean_) / safe_scale

    def to_dict(self, feature_columns: list[str] | None = None) -> dict:
        return {
            "type": "StandardScaler",
            "mean": [float(v) for v in self.mean_],
            "scale": [float(v) for v in self.scale_],
            "var": [float(v) for v in self.var_],
            "feature_columns": list(feature_columns or FEATURE_COLUMNS),
        }

    @classmethod
    def from_sklearn(cls, scaler, feature_columns: list[str] | None = None) -> "JsonStandardScaler":
        return cls(
            mean=scaler.mean_.tolist(),
            scale=scaler.scale_.tolist(),
            var=scaler.var_.tolist(),
            feature_columns=feature_columns,
        )

    @classmethod
    def load_json(cls, path: str) -> "JsonStandardScaler":
        with open(path, "r", encoding="utf-8") as fh:
            payload = json.load(fh)
        if "scaler" in payload and isinstance(payload["scaler"], dict):
            s_obj = payload["scaler"]
            fc = payload.get("feature_columns") or s_obj.get("feature_columns")
            return cls(
                mean=s_obj["mean"],
                scale=s_obj["scale"],
                var=s_obj.get("var"),
                feature_columns=fc,
            )
        return cls(
            mean=payload["mean"],
            scale=payload["scale"],
            var=payload.get("var"),
            feature_columns=payload.get("feature_columns"),
        )


class JsonLabelEncoder:
    """Portable JSON-backed LabelEncoder replacement (pure NumPy, zero pickle dependency)."""

    def __init__(self, classes: list[str]):
        if not classes:
            raise ValueError("JsonLabelEncoder requires a non-empty classes list.")
        self.classes_ = np.asarray([str(c) for c in classes], dtype=object)
        self._index = {str(c): idx for idx, c in enumerate(self.classes_)}

    def transform(self, labels) -> np.ndarray:
        return np.asarray([self._index[normalize_workload_label(lbl)] for lbl in labels], dtype=np.int64)

    def inverse_transform(self, indices) -> np.ndarray:
        return np.asarray([str(self.classes_[int(i)]) for i in indices], dtype=object)

    def to_dict(self) -> dict:
        return {
            "type": "LabelEncoder",
            "classes": [str(c) for c in self.classes_],
        }

    @classmethod
    def load_json(cls, path: str) -> "JsonLabelEncoder":
        with open(path, "r", encoding="utf-8") as fh:
            payload = json.load(fh)
        if isinstance(payload, dict) and "label_encoder" in payload:
            classes = payload["label_encoder"]["classes"]
        else:
            classes = payload["classes"] if isinstance(payload, dict) else payload
        return cls(classes=[str(c) for c in classes])


def build_preprocessor_manifest(
    json_scaler: JsonStandardScaler,
    json_le: JsonLabelEncoder,
    feature_columns: list[str] | None = None,
) -> dict:
    """Construct the versioned preprocessor.json payload."""
    cols = list(feature_columns or FEATURE_COLUMNS)
    return {
        "schema_version": PREPROCESSOR_SCHEMA_VERSION,
        "format": PREPROCESSOR_FORMAT,
        "feature_columns": cols,
        "scaler": {
            "type": "StandardScaler",
            "mean": [float(v) for v in json_scaler.mean_],
            "scale": [float(v) for v in json_scaler.scale_],
            "var": [float(v) for v in json_scaler.var_],
        },
        "label_encoder": {
            "type": "LabelEncoder",
            "classes": [str(c) for c in json_le.classes_],
        },
    }


def load_preprocessor_manifest(path: str) -> tuple[JsonStandardScaler, JsonLabelEncoder, list[str]]:
    """Load and validate a versioned FocusOS preprocessor.json manifest."""
    if not os.path.exists(path):
        raise FileNotFoundError(f"FocusOS preprocessor manifest not found at '{path}'.")
    with open(path, "r", encoding="utf-8") as fh:
        payload = json.load(fh)
    if not isinstance(payload, dict):
        raise ValueError(f"Invalid preprocessor manifest at '{path}': expected JSON object.")
    version = payload.get("schema_version")
    if version != PREPROCESSOR_SCHEMA_VERSION:
        raise ValueError(
            f"Unsupported preprocessor schema_version={version!r} in '{path}' "
            f"(expected {PREPROCESSOR_SCHEMA_VERSION})."
        )
    feature_columns = payload.get("feature_columns")
    if not isinstance(feature_columns, list) or not feature_columns:
        raise ValueError(f"Missing or empty 'feature_columns' in '{path}'.")
    scaler_cfg = payload.get("scaler")
    le_cfg = payload.get("label_encoder")
    if not isinstance(scaler_cfg, dict) or not isinstance(le_cfg, dict):
        raise ValueError(f"Preprocessor manifest '{path}' must include 'scaler' and 'label_encoder' objects.")

    scaler = JsonStandardScaler(
        mean=scaler_cfg["mean"],
        scale=scaler_cfg["scale"],
        var=scaler_cfg.get("var"),
        feature_columns=feature_columns,
    )
    label_encoder = JsonLabelEncoder(classes=le_cfg["classes"])
    return scaler, label_encoder, [str(c) for c in feature_columns]


# ──────────────────────────────────────────────────────────────────────
# Inference Predictor
# ──────────────────────────────────────────────────────────────────────
class WorkloadPredictor:
    """Production inference predictor for 7-class FocusOS workload classification."""

    def __init__(self, models_dir: str = None):
        if not models_dir or not os.path.exists(os.path.join(models_dir, "xgboost_model.json")):
            candidates = [
                MODELS_DIR,
                os.path.join(REPO_ROOT, "focusos/models/models_saved"),
            ]
            for c in candidates:
                if os.path.exists(os.path.join(c, "xgboost_model.json")):
                    models_dir = c
                    break
        self.models_dir = models_dir or MODELS_DIR

        preprocessor_path = os.path.join(self.models_dir, PREPROCESSOR_FILENAME)
        self.scaler, self.label_encoder, self.feature_columns = load_preprocessor_manifest(
            preprocessor_path
        )

        model_path = os.path.join(self.models_dir, "xgboost_model.json")
        if not os.path.exists(model_path):
            raise FileNotFoundError(f"FocusOS XGBoost model not found at '{model_path}'.")
        self.xgb = xgb.XGBClassifier()
        self.xgb.load_model(model_path)

        # Pre-cache scaler arrays, normalized class labels, and native XGBoost Booster
        # to avoid single-row sklearn/DataFrame wrapper overhead on every live cycle.
        self._scaler_mean = np.asarray(self.scaler.mean_, dtype=np.float64)
        raw_scale = np.asarray(self.scaler.scale_, dtype=np.float64)
        self._scaler_scale = np.where(raw_scale == 0.0, 1.0, raw_scale)
        self._classes: tuple[str, ...] = tuple(
            normalize_workload_label(c) for c in self.label_encoder.classes_
        )
        self._feature_columns_tuple: tuple[str, ...] = tuple(self.feature_columns)
        self._booster: xgb.Booster = self.xgb.get_booster()
        self._booster.set_param({"nthread": 1})

    def predict(self, features_df: pd.DataFrame) -> dict | list[dict] | None:
        """
        Predict workload for one or more feature rows across all 7 classes.

        Returns
        -------
        dict for a single row, list[dict] for multiple rows, or None if empty.
        """
        if features_df is None or features_df.empty:
            return None

        raw_row = features_df.attrs.get("_raw_row")
        if (
            raw_row is not None
            and len(features_df) == 1
            and tuple(features_df.columns) == self._feature_columns_tuple
        ):
            X_arr = raw_row
        elif tuple(features_df.columns) == self._feature_columns_tuple:
            X_arr = np.ascontiguousarray(features_df.to_numpy(dtype=np.float64, copy=False))
        else:
            work_df = features_df
            if any(
                alias in work_df.columns and canon not in work_df.columns
                for alias, canon in _COLUMN_ALIASES.items()
            ):
                work_df = work_df.rename(columns=_COLUMN_ALIASES)

            missing = sorted(set(self._feature_columns_tuple) - set(work_df.columns))
            if missing:
                raise ValueError(f"Input is missing required features: {missing}")

            X_arr = np.ascontiguousarray(
                work_df[list(self._feature_columns_tuple)].to_numpy(dtype=np.float64)
            )

        if X_arr.ndim == 1:
            X_arr = X_arr.reshape(1, -1)
        if not np.isfinite(X_arr).all():
            raise ValueError("Input contains NaN or non-finite feature values.")

        scaled = np.ascontiguousarray((X_arr - self._scaler_mean) / self._scaler_scale, dtype=np.float64)
        classes = self._classes
        n_rows = len(scaled)
        n_classes = len(classes)
        probs = np.asarray(self._booster.inplace_predict(scaled), dtype=np.float64).reshape(
            n_rows, n_classes
        )

        if n_rows == 1:
            row_probs = probs[0]
            pred_idx = int(np.argmax(row_probs))
            prob_list = row_probs.tolist()
            return {
                "workload": classes[pred_idx],
                "confidence": round(prob_list[pred_idx] * 100.0, 2),
                "probabilities": {
                    classes[j]: round(prob_list[j] * 100.0, 2)
                    for j in range(n_classes)
                },
            }

        results = []
        for i in range(n_rows):
            row_probs = probs[i]
            pred_idx = int(np.argmax(row_probs))
            prob_list = row_probs.tolist()
            results.append(
                {
                    "workload": classes[pred_idx],
                    "confidence": round(prob_list[pred_idx] * 100.0, 2),
                    "probabilities": {
                        classes[j]: round(prob_list[j] * 100.0, 2)
                        for j in range(n_classes)
                    },
                }
            )

        return results


# ──────────────────────────────────────────────────────────────────────
# Production Live Inference Service
# ──────────────────────────────────────────────────────────────────────
_GLOBAL_PREDICTOR: WorkloadPredictor | None = None
_GLOBAL_PREDICTOR_LOCK = threading.Lock()


def reset_predictor() -> None:
    """Clear the cached singleton predictor (used after retraining or in tests)."""
    global _GLOBAL_PREDICTOR
    with _GLOBAL_PREDICTOR_LOCK:
        _GLOBAL_PREDICTOR = None


def get_predictor(models_dir: str = None) -> WorkloadPredictor:
    """Thread-safe singleton accessor for WorkloadPredictor."""
    global _GLOBAL_PREDICTOR
    if models_dir is not None:
        return WorkloadPredictor(models_dir=models_dir)
    if _GLOBAL_PREDICTOR is None:
        with _GLOBAL_PREDICTOR_LOCK:
            if _GLOBAL_PREDICTOR is None:
                _GLOBAL_PREDICTOR = WorkloadPredictor()
    return _GLOBAL_PREDICTOR


MIN_CONTIGUOUS_ROWS = 5
MAX_STALE_WINDOW_SEC = 15.0


def predict_live_workload(
    window_df: pd.DataFrame = None,
    db_path: str = None,
    *,
    max_stale_sec: float = MAX_STALE_WINDOW_SEC,
    min_rows: int = MIN_CONTIGUOUS_ROWS,
    now=None,
) -> dict:
    """
    Executes live 7-class workload inference using XGBoost on the current sliding window.
    Maintains full backwards compatibility for daemon, OS Doctor, and Streamlit consumers.
    """
    import time
    from config import DB_PATH
    from focusos.feature_engineer import (
        extract_features,
        extract_features_from_db_with_status,
        truncate_contiguous_window,
    )
    from utils.helpers import to_utc_epoch

    empty_probs = {cls: (1.0 if cls == "IDLE" else 0.0) for cls in sorted(EXPECTED_CLASSES)}

    def _invalid_response(status: str, count: int = 0) -> dict:
        return {
            "workload": "IDLE",
            "workload_raw": "idle",
            "confidence": 0.0,
            "confidence_pct": 0.0,
            "probabilities": empty_probs,
            "features": {},
            "model_type": "xgboost",
            "sample_count": count,
            "is_valid": False,
            "status": status,
        }

    try:
        if window_df is None:
            target_db = db_path if db_path else DB_PATH
            feats_df, sample_count, db_status = extract_features_from_db_with_status(
                db_path=target_db,
                max_stale_sec=max_stale_sec,
                min_rows=min_rows,
                now=now,
            )
            if db_status in ("empty_window", "stale_window", "insufficient_window"):
                return _invalid_response(db_status, sample_count)
        else:
            if window_df.empty:
                return _invalid_response("empty_window", 0)

            if "timestamp" in window_df.columns:
                ref_now = time.time() if now is None else to_utc_epoch(now)
                latest_epoch = to_utc_epoch(window_df["timestamp"].iloc[-1])
                if (
                    latest_epoch is None
                    or ref_now is None
                    or (max_stale_sec is not None and (ref_now - latest_epoch) > max_stale_sec)
                ):
                    return _invalid_response("stale_window", 0)

            window_df = truncate_contiguous_window(window_df)
            if window_df is None or len(window_df) < min_rows:
                return _invalid_response(
                    "insufficient_window",
                    0 if window_df is None else len(window_df),
                )

            sample_count = len(window_df)
            feats_df = extract_features(window_df)

        if feats_df is None or feats_df.empty:
            return {
                "workload": "UNKNOWN",
                "workload_raw": "unknown",
                "confidence": 0.0,
                "confidence_pct": 0.0,
                "probabilities": {},
                "features": {},
                "model_type": "xgboost",
                "sample_count": sample_count,
                "is_valid": False,
                "status": "feature_extraction_failed",
            }

        predictor = get_predictor()
        pred = predictor.predict(feats_df)
        if isinstance(pred, list):
            pred = pred[0]

        norm_wl = normalize_workload_label(pred.get("workload", "IDLE"))
        raw_wl = norm_wl.lower()
        conf_pct = float(pred.get("confidence", 0.0))
        conf_ratio = round(conf_pct / 100.0, 4)

        probs_pct = pred.get("probabilities", {})
        probs_ratio = {normalize_workload_label(k): round(float(v) / 100.0, 4) for k, v in probs_pct.items()}
        feat_vals = feats_df.to_numpy(dtype=np.float64, copy=False)[0].tolist()
        features_dict = dict(zip(feats_df.columns, feat_vals))

        return {
            "workload": norm_wl,
            "workload_raw": raw_wl,
            "confidence": conf_ratio,
            "confidence_pct": conf_pct,
            "probabilities": probs_ratio,
            "probabilities_pct": {normalize_workload_label(k): float(v) for k, v in probs_pct.items()},
            "features": features_dict,
            "model_type": "xgboost",
            "sample_count": sample_count,
            "is_valid": True,
            "status": "ok",
        }
    except Exception as exc:
        return {
            "workload": "UNKNOWN",
            "workload_raw": "unknown",
            "confidence": 0.0,
            "confidence_pct": 0.0,
            "probabilities": {},
            "features": {},
            "model_type": "xgboost",
            "sample_count": 0,
            "is_valid": False,
            "error": str(exc),
            "status": "error",
        }


# ──────────────────────────────────────────────────────────────────────
# Training Pipeline
# ──────────────────────────────────────────────────────────────────────
def _write_json_artifacts(
    target_dir: str,
    json_scaler: JsonStandardScaler,
    json_le: JsonLabelEncoder,
    model_src_path: str | None = None,
) -> None:
    os.makedirs(target_dir, exist_ok=True)
    manifest = build_preprocessor_manifest(json_scaler, json_le, FEATURE_COLUMNS)
    preprocessor_path = os.path.join(target_dir, PREPROCESSOR_FILENAME)
    with open(preprocessor_path, "w", encoding="utf-8") as fh:
        json.dump(manifest, fh, indent=2)
    if model_src_path and os.path.abspath(model_src_path) != os.path.abspath(
        os.path.join(target_dir, "xgboost_model.json")
    ):
        shutil.copy2(model_src_path, os.path.join(target_dir, "xgboost_model.json"))
    # Remove obsolete pickle and split-JSON artifacts if present
    for stale_file in (
        "scaler.pkl",
        "label_encoder.pkl",
        "feature_columns.pkl",
        "scaler.json",
        "label_encoder.json",
        "feature_columns.json",
    ):
        stale_path = os.path.join(target_dir, stale_file)
        if os.path.exists(stale_path):
            os.remove(stale_path)


def train_classifier(dataset_path: str = DATASET_PATH, models_dir: str = MODELS_DIR) -> dict:
    from sklearn.metrics import classification_report, confusion_matrix
    from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
    from sklearn.preprocessing import LabelEncoder, StandardScaler
    print("\n" + "═" * 68)
    print("  FocusOS — 7-Class Hardware-Agnostic XGBoost Classifier Training")
    print("═" * 68)

    os.makedirs(models_dir, exist_ok=True)

    if not os.path.exists(dataset_path):
        raise FileNotFoundError(
            f"Dataset not found: {dataset_path}. Expected collectors/focusos_training_data_v5.csv."
        )

    df = pd.read_csv(dataset_path)
    if any(alias in df.columns and canon not in df.columns for alias, canon in _COLUMN_ALIASES.items()):
        df = df.rename(columns=_COLUMN_ALIASES)

    print(f"[train] Loaded {len(df)} rows from {dataset_path}")

    required_cols = FEATURE_COLUMNS + ["workload_label"]
    missing = sorted(set(required_cols) - set(df.columns))
    if missing:
        raise ValueError(f"CSV is missing columns: {missing}")

    df[FEATURE_COLUMNS] = df[FEATURE_COLUMNS].apply(pd.to_numeric, errors="coerce")
    finite_mask = np.isfinite(df[FEATURE_COLUMNS].to_numpy()).all(axis=1)
    n_bad = int((~finite_mask).sum())
    if n_bad:
        print(f"[train] Dropping {n_bad} rows with non-finite values.")
        df = df.loc[finite_mask].copy()

    non_neg = [
        "cpu_mean",
        "cpu_max",
        "cpu_variance",
        "ram_mean",
        "network_mean",
        "net_variance",
        "disk_io_mean",
        "process_count_mean",
        "thread_count_mean",
        "load_avg",
        "ctx_switches_per_core",
    ]
    neg_mask = (df[non_neg] >= 0).all(axis=1)
    n_neg = int((~neg_mask).sum())
    if n_neg:
        print(f"[train] Dropping {n_neg} rows with negative constraint violations.")
        df = df.loc[neg_mask].copy()

    df["workload_label"] = df["workload_label"].map(normalize_workload_label)
    actual_classes = set(df["workload_label"].unique())
    if actual_classes != EXPECTED_CLASSES:
        raise ValueError(f"Expected 7 classes {sorted(EXPECTED_CLASSES)}, got {sorted(actual_classes)}")

    print(f"[train] Final clean dataset: {len(df)} rows, {df['workload_label'].nunique()} classes")
    print(f"[train] Class distribution:\n{df['workload_label'].value_counts().to_string()}\n")

    X = df[FEATURE_COLUMNS].to_numpy(dtype=np.float64)
    y_raw = df["workload_label"].values

    le = LabelEncoder()
    y = le.fit_transform(y_raw)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    print(f"[train] Split: {len(X_train)} train / {len(X_test)} test")

    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    json_scaler = JsonStandardScaler.from_sklearn(scaler, FEATURE_COLUMNS)
    json_le = JsonLabelEncoder([str(c) for c in le.classes_])

    print("[train] Fitting 7-class XGBClassifier...")
    model = xgb.XGBClassifier(
        n_estimators=220,
        max_depth=6,
        learning_rate=0.08,
        subsample=0.85,
        colsample_bytree=0.85,
        min_child_weight=3,
        gamma=0.1,
        reg_alpha=0.05,
        reg_lambda=1.0,
        objective="multi:softprob",
        num_class=len(EXPECTED_CLASSES),
        random_state=42,
        eval_metric="mlogloss",
        n_jobs=-1,
    )
    model.fit(
        X_train_scaled,
        y_train,
        eval_set=[(X_test_scaled, y_test)],
        verbose=False,
    )

    y_pred = model.predict(X_test_scaled)
    accuracy = float(np.mean(y_pred == y_test))
    target_names = [str(c) for c in le.classes_]

    print(f"\n[eval] Test Accuracy: {accuracy * 100:.2f}%")
    print("\n[eval] Classification Report:")
    print(classification_report(y_test, y_pred, target_names=target_names))
    print("[eval] Confusion Matrix:")
    cm = confusion_matrix(y_test, y_pred)
    cm_df = pd.DataFrame(cm, index=target_names, columns=target_names)
    print(cm_df.to_string())

    print("\n[eval] 5-Fold Stratified Cross-Validation on full dataset...")
    X_full_scaled = json_scaler.transform(X)
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    cv_scores = cross_val_score(model, X_full_scaled, y, cv=cv, scoring="accuracy")
    print(f"[eval] CV Accuracy: {cv_scores.mean() * 100:.2f}% ± {cv_scores.std() * 100:.2f}%")

    print("\n[eval] Top-10 Feature Importances (gain):")
    importances = model.feature_importances_
    feat_imp = sorted(zip(FEATURE_COLUMNS, importances), key=lambda x: x[1], reverse=True)
    for rank, (feat, imp) in enumerate(feat_imp[:10], 1):
        bar = "█" * int(imp * 50)
        print(f"  {rank:>2}. {feat:<28s} {imp:.4f}  {bar}")

    model_path = os.path.join(models_dir, "xgboost_model.json")
    model.save_model(model_path)
    _write_json_artifacts(models_dir, json_scaler, json_le)

    reset_predictor()
    print(f"[train] ✓ Saved {PREPROCESSOR_FILENAME}, xgboost_model.json → {models_dir}/")
    print("═" * 68 + "\n")
    return {
        "test_accuracy": accuracy,
        "cv_mean": float(cv_scores.mean()),
        "cv_std": float(cv_scores.std()),
        "classes": target_names,
        "models_dir": models_dir,
    }


if __name__ == "__main__":
    train_classifier()
