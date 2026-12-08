"""
FocusOS Deterministic Workload Classifier Adapter
Provides non-breaking 7-class prediction contracts (WorkloadPredictor and
predict_live_workload) backed by the deterministic FocusOS attribution engine
without loading XGBoost, scikit-learn, or serialized pickle/joblib artifacts.

Workload classes:
idle · browsing · coding · compilation · gaming · media_processing · video_call
"""

from collections import deque
import json
import os
import sys
import threading
import numpy as np
import pandas as pd

CURRENT_FILE = os.path.abspath(__file__)
PROJECT_DIR = os.path.dirname(CURRENT_FILE)
REPO_ROOT = os.path.dirname(os.path.dirname(PROJECT_DIR))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

import config
from focusos.rules.process_vocab import WORKLOAD_BUCKETS
from focusos.rules.rule_engine import evaluate
from focusos.state_manager import WorkloadStateManager

MODELS_DIR = os.path.join(PROJECT_DIR, "models_saved")

# Full 22-Feature Schema preserved for public contract compatibility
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

EXPECTED_CLASSES = {
    "idle",
    "browsing",
    "coding",
    "compilation",
    "gaming",
    "media_processing",
    "video_call",
}

_ORDERED_CLASSES = sorted(EXPECTED_CLASSES)


def _normalize_probabilities(raw_scores: dict[str, float], default_class: str = "idle") -> tuple[dict[str, float], dict[str, float]]:
    """Returns (probabilities_ratio [0..1], probabilities_pct [0..100]) across all 7 classes."""
    clean = {cls: max(0.0, float(raw_scores.get(cls, 0.0))) for cls in _ORDERED_CLASSES}
    total = sum(clean.values())
    if total <= 0.0:
        clean = {cls: (1.0 if cls == default_class else 0.0) for cls in _ORDERED_CLASSES}
        total = 1.0

    probs_ratio = {cls: round(clean[cls] / total, 4) for cls in _ORDERED_CLASSES}
    probs_pct = {cls: round((clean[cls] / total) * 100.0, 2) for cls in _ORDERED_CLASSES}
    return probs_ratio, probs_pct


class WorkloadPredictor:
    """Deterministic 7-class workload predictor preserving the legacy predictor interface."""

    def __init__(self, models_dir: str = None):
        self.models_dir = models_dir or MODELS_DIR
        self.feature_columns = list(FEATURE_COLUMNS)

    @staticmethod
    def _score_feature_row(row: pd.Series) -> dict:
        cpu_mean = float(row.get("cpu_mean", 0.0))
        cpu_max = float(row.get("cpu_max", cpu_mean))
        ram_mean = float(row.get("ram_mean", 0.0))
        net_mean = float(row.get("network_mean", 0.0))
        net_sym = float(row.get("network_symmetry", 0.0))
        udp_tcp = float(row.get("udp_tcp_ratio", 0.0))
        disk_io = float(row.get("disk_io_mean", 0.0))
        load_avg = float(row.get("load_avg", 0.0))
        compiler_active = int(round(float(row.get("compiler_active", 0.0))))
        vscode_active = int(round(float(row.get("vscode_active", 0.0))))
        browser_active = int(round(float(row.get("browser_active", 0.0))))

        idle_thresh = float(getattr(config, "RULE_IDLE_CPU_THRESHOLD", 10.0))
        raw = {cls: 0.0 for cls in _ORDERED_CLASSES}

        if cpu_mean < idle_thresh and not (compiler_active or vscode_active or browser_active):
            raw["idle"] = max(0.6, 1.0 - (cpu_mean / max(1.0, idle_thresh)))
        else:
            if compiler_active:
                raw["compilation"] = 0.55 + 0.45 * min(1.0, max(cpu_mean, cpu_max) / 80.0)
            if vscode_active:
                raw["coding"] = 0.45 + 0.35 * min(1.0, cpu_mean / 60.0)
            if browser_active:
                raw["browsing"] = 0.35 + 0.30 * min(1.0, (cpu_mean + net_mean * 10.0) / 60.0)
            if net_sym >= 0.45 and udp_tcp >= 0.25 and net_mean >= 0.05:
                raw["video_call"] = 0.45 + 0.40 * min(1.0, net_sym)
            if disk_io >= 15.0 and cpu_mean >= 35.0 and not compiler_active:
                raw["media_processing"] = 0.40 + 0.40 * min(1.0, cpu_mean / 85.0)
            if cpu_mean >= 65.0 and ram_mean >= 50.0 and load_avg >= 0.7 and not (compiler_active or vscode_active):
                raw["gaming"] = 0.35 + 0.35 * min(1.0, cpu_mean / 95.0)

            if sum(raw.values()) <= 0.0:
                if cpu_mean < idle_thresh:
                    raw["idle"] = 1.0
                else:
                    raw["coding"] = 0.50

        _, probs_pct = _normalize_probabilities(raw)
        top_cls = max(probs_pct, key=probs_pct.get)
        conf_pct = round(float(probs_pct[top_cls]), 2)
        return {
            "workload": top_cls,
            "confidence": conf_pct,
            "probabilities": probs_pct,
        }

    def predict(self, features_df: pd.DataFrame) -> dict | list[dict] | None:
        """Predict deterministic 7-class workload for one or more 22-feature rows."""
        if features_df is None or features_df.empty:
            return None

        missing = sorted(set(FEATURE_COLUMNS) - set(features_df.columns))
        if missing:
            raise ValueError(f"Input is missing required features: {missing}")

        x_input = features_df[FEATURE_COLUMNS].astype(float)
        if not np.isfinite(x_input.to_numpy()).all():
            raise ValueError("Input contains NaN or non-finite feature values.")

        results = [self._score_feature_row(x_input.iloc[i]) for i in range(len(x_input))]
        return results[0] if len(results) == 1 else results


_GLOBAL_PREDICTOR = None
_GLOBAL_PREDICTOR_LOCK = threading.Lock()


def get_predictor(models_dir: str = None) -> WorkloadPredictor:
    """Thread-safe singleton accessor for the deterministic WorkloadPredictor adapter."""
    global _GLOBAL_PREDICTOR
    if _GLOBAL_PREDICTOR is None:
        with _GLOBAL_PREDICTOR_LOCK:
            if _GLOBAL_PREDICTOR is None:
                _GLOBAL_PREDICTOR = WorkloadPredictor(models_dir=models_dir)
    return _GLOBAL_PREDICTOR


def reset_predictor() -> None:
    """Reset the singleton predictor instance (useful for isolated tests)."""
    global _GLOBAL_PREDICTOR
    with _GLOBAL_PREDICTOR_LOCK:
        _GLOBAL_PREDICTOR = None


MIN_CONTIGUOUS_ROWS = 5
MAX_STALE_WINDOW_SEC = 15.0


def _extract_processes_from_window(window_df: pd.DataFrame) -> list[dict]:
    """Parses process snapshots from the latest row of a layer1_sys DataFrame."""
    if "process_data" not in window_df.columns or window_df.empty:
        return []

    for idx in range(len(window_df) - 1, -1, -1):
        raw = window_df["process_data"].iloc[idx]
        if not raw:
            continue
        try:
            parsed = json.loads(raw) if isinstance(raw, str) else raw
        except (TypeError, ValueError):
            continue
        if not isinstance(parsed, list):
            continue

        procs = []
        for idx_p, entry in enumerate(parsed):
            if isinstance(entry, dict):
                procs.append({
                    "pid": entry.get("pid", idx_p + 1),
                    "name": str(entry.get("name", "")),
                    "cpu_percent": float(entry.get("cpu_percent", entry.get("cpu", 0.0)) or 0.0),
                    "memory_rss_mb": float(entry.get("memory_rss_mb", entry.get("rss_mb", 0.0)) or 0.0),
                })
            elif isinstance(entry, (list, tuple)) and len(entry) >= 2:
                # layer1_system stores [name, cpu_percent] or [name, cpu_percent, rss_mb]
                name = str(entry[0] or "")
                cpu_val = float(entry[1] or 0.0)
                rss_val = float(entry[2] or 0.0) if len(entry) >= 3 else 0.0
                procs.append({
                    "pid": idx_p + 1,
                    "name": name,
                    "cpu_percent": cpu_val,
                    "memory_rss_mb": rss_val,
                })
        if procs:
            return procs
    return []


def predict_live_workload(
    window_df: pd.DataFrame = None,
    db_path: str = None,
    *,
    max_stale_sec: float = MAX_STALE_WINDOW_SEC,
    min_rows: int = MIN_CONTIGUOUS_ROWS,
    now=None,
) -> dict:
    """
    Executes deterministic 7-class workload classification over a telemetry window.

    Returns the standardized 7-class prediction dictionary without loading ML runtimes:
    {
        "workload": "IDLE" | "BROWSING" | "CODING" | "COMPILATION" | "GAMING" | "MEDIA_PROCESSING" | "VIDEO_CALL" | "UNKNOWN",
        "workload_raw": str,
        "confidence": float (0.0 to 1.0),
        "confidence_pct": float (0.0 to 100.0),
        "probabilities": dict[str, float] (7 classes, 0.0 to 1.0),
        "probabilities_pct": dict[str, float] (7 classes, 0.0 to 100.0),
        "features": dict of 22 features,
        "model_type": "deterministic_rule_engine",
        "sample_count": int,
        "is_valid": bool,
        "status": str
    }
    """
    import time
    from config import DB_PATH
    from focusos.sliding_window import get_window_from_db
    from focusos.feature_engineer import extract_features, truncate_contiguous_window
    from utils.helpers import to_utc_epoch

    idle_probs_ratio, idle_probs_pct = _normalize_probabilities({"idle": 1.0}, default_class="idle")

    try:
        if window_df is None:
            target_db = db_path if db_path else DB_PATH
            window_df = get_window_from_db(
                db_path=target_db,
                max_stale_sec=max_stale_sec,
                now=now,
            )

        if window_df is None or window_df.empty:
            return {
                "workload": "IDLE",
                "workload_raw": "idle",
                "confidence": 0.0,
                "confidence_pct": 0.0,
                "probabilities": idle_probs_ratio,
                "probabilities_pct": idle_probs_pct,
                "features": {},
                "model_type": "deterministic_rule_engine",
                "sample_count": 0,
                "is_valid": False,
                "status": "empty_window",
            }

        if "timestamp" in window_df.columns:
            ref_now = time.time() if now is None else to_utc_epoch(now)
            latest_epoch = to_utc_epoch(window_df["timestamp"].iloc[-1])
            if latest_epoch is None or ref_now is None or (
                max_stale_sec is not None and (ref_now - latest_epoch) > max_stale_sec
            ):
                return {
                    "workload": "IDLE",
                    "workload_raw": "idle",
                    "confidence": 0.0,
                    "confidence_pct": 0.0,
                    "probabilities": idle_probs_ratio,
                    "probabilities_pct": idle_probs_pct,
                    "features": {},
                    "model_type": "deterministic_rule_engine",
                    "sample_count": 0,
                    "is_valid": False,
                    "status": "stale_window",
                }

        window_df = truncate_contiguous_window(window_df)
        if window_df is None or len(window_df) < min_rows:
            return {
                "workload": "IDLE",
                "workload_raw": "idle",
                "confidence": 0.0,
                "confidence_pct": 0.0,
                "probabilities": idle_probs_ratio,
                "probabilities_pct": idle_probs_pct,
                "features": {},
                "model_type": "deterministic_rule_engine",
                "sample_count": 0 if window_df is None else len(window_df),
                "is_valid": False,
                "status": "insufficient_window",
            }

        feats_df = extract_features(window_df)
        if feats_df is None or feats_df.empty:
            return {
                "workload": "UNKNOWN",
                "workload_raw": "unknown",
                "confidence": 0.0,
                "confidence_pct": 0.0,
                "probabilities": {cls: 0.0 for cls in _ORDERED_CLASSES},
                "probabilities_pct": {cls: 0.0 for cls in _ORDERED_CLASSES},
                "features": {},
                "model_type": "deterministic_rule_engine",
                "sample_count": len(window_df),
                "is_valid": False,
                "status": "feature_extraction_failed",
            }

        features_dict = feats_df.iloc[0].to_dict()
        procs = _extract_processes_from_window(window_df)

        latest = window_df.iloc[-1]
        sys_cpu = float(latest.get("cpu_usage_percent", features_dict.get("cpu_mean", 0.0)) or 0.0)
        mem_used_raw = float(latest.get("memory_used", 0.0) or 0.0)
        mem_used_mb = mem_used_raw / (1024 * 1024) if mem_used_raw > 1024 else mem_used_raw
        sys_metrics = {
            "cpu_usage_percent": sys_cpu,
            "memory_used": mem_used_mb,
            "memory_percent": float(latest.get("memory_percent", features_dict.get("ram_mean", 0.0)) or 0.0),
        }

        if procs:
            local_history = deque(maxlen=int(getattr(config, "RULE_HISTORY_LEN", 8)))
            scores = evaluate(procs, sys_metrics, bucket_history=local_history)
            sm = WorkloadStateManager()
            state = sm.update(scores, sys_metrics)
            norm_wl = str(state.get("workload", "IDLE")).upper()
            raw_wl = norm_wl.lower()

            raw_dist = {cls: 0.0 for cls in _ORDERED_CLASSES}
            if norm_wl == "IDLE":
                raw_dist["idle"] = 1.0
                conf_pct = 100.0
            else:
                for bucket_name, b_data in scores.items():
                    b_key = bucket_name.lower()
                    if b_key in raw_dist:
                        raw_dist[b_key] = max(0.0, float(b_data.get("score", 0.0)))
                conf_pct = float(state.get("confidence", round(float(state.get("score", 0.0)) * 100.0, 2)))

            probs_ratio, probs_pct = _normalize_probabilities(
                raw_dist,
                default_class=raw_wl if raw_wl in EXPECTED_CLASSES else "idle",
            )
            conf_ratio = round(min(1.0, max(0.0, conf_pct / 100.0)), 4)
        else:
            pred = get_predictor().predict(feats_df)
            if isinstance(pred, list):
                pred = pred[0]
            raw_wl = str(pred.get("workload", "idle")).lower()
            norm_wl = raw_wl.upper()
            conf_pct = round(float(pred.get("confidence", 0.0)), 2)
            conf_ratio = round(min(1.0, max(0.0, conf_pct / 100.0)), 4)
            probs_pct = pred.get("probabilities", idle_probs_pct)
            probs_ratio = {k: round(float(v) / 100.0, 4) for k, v in probs_pct.items()}

        return {
            "workload": norm_wl,
            "workload_raw": raw_wl,
            "confidence": conf_ratio,
            "confidence_pct": conf_pct,
            "probabilities": probs_ratio,
            "probabilities_pct": probs_pct,
            "features": features_dict,
            "model_type": "deterministic_rule_engine",
            "sample_count": len(window_df),
            "is_valid": True,
            "status": "ok",
        }
    except Exception as exc:
        return {
            "workload": "UNKNOWN",
            "workload_raw": "unknown",
            "confidence": 0.0,
            "confidence_pct": 0.0,
            "probabilities": {cls: 0.0 for cls in _ORDERED_CLASSES},
            "probabilities_pct": {cls: 0.0 for cls in _ORDERED_CLASSES},
            "features": {},
            "model_type": "deterministic_rule_engine",
            "sample_count": 0,
            "is_valid": False,
            "error": str(exc),
            "status": "error",
        }
