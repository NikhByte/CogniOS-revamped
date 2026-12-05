""" featuring raw data to useful data."""
import sqlite3
import json
import math
import os
import sys
import time
import numpy as np
import pandas as pd

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
# single source of truth for where the fitted scaler lives (absolute path)
from config import DB_PATH
from utils.helpers import contiguous_suffix_start_index, to_utc_epoch

MAX_SYS_GAP_SEC = 5.0
MAX_PROC_GAP_SEC = 15.0
MAX_PROC_LAG_SEC = 15.0
MAX_SESSION_STALE_SEC = 15.0

# The 24 features the Isolation Forest is trained on, in a FIXED order.
# os_doctor_db.py (training table), i_forest_train.py and inference all import
# this list, so the column order can never drift between them.
ML_FEATURES = [
    # A. scheduler / CPU contention
    "nr_running_per_core",
    "involuntary_context_switch_rate",
    "uninterruptible_d_state_count",
    # B. CPU
    "cpu_usage_percent",
    "cpu_usage_percent_gradient",
    "cpu_iowait_time",              # NOTE: percent of CPU time in iowait, not seconds since boot
    "cpu_psi_some_avg10",
    # C. memory
    "memory_percent",
    "memory_percent_gradient",
    "memory_psi_full_avg10",
    "direct_reclaim_rate",
    "major_page_fault_rate",
    "swap_out_rate",
    # D. storage / I/O
    "disk_read_mb_s",
    "disk_write_mb_s",
    "io_latency",
    "io_psi_some_avg10",
    "io_psi_full_avg10",
    # E. resource leaks
    "open_fds_gradient",
    "thread_count_gradient",
    "zombie_process_count",
    # F. hardware / thermal
    "cpu_frequency_deviation",
    "thermal_throttling_events",
    # G. network
    "tcp_retrans_rate",
]

# Linux /proc-derived ML features that must not be NULL when exporting baselines.
PROC_ML_FEATURES = (
    "nr_running_per_core",
    "involuntary_context_switch_rate",
    "uninterruptible_d_state_count",
    "cpu_iowait_time",
    "cpu_psi_some_avg10",
    "memory_psi_full_avg10",
    "direct_reclaim_rate",
    "major_page_fault_rate",
    "io_psi_some_avg10",
    "io_psi_full_avg10",
    "open_fds_gradient",
    "tcp_retrans_rate",
)

# Fault counters that remain zero at rest on healthy Linux hosts.
ZERO_AT_REST_FEATURES = (
    "uninterruptible_d_state_count",
    "memory_psi_full_avg10",
    "direct_reclaim_rate",
    "swap_out_rate",
    "io_psi_full_avg10",
    "zombie_process_count",
    "thermal_throttling_events",
)

# Continuous Linux features expected to vary across healthy ticks and receive positive tree splits.
CONTINUOUS_LINUX_FEATURES = tuple(
    feat for feat in ML_FEATURES if feat not in ZERO_AT_REST_FEATURES
)

# Host-dependent steady-state resource features calibrated via rolling healthy IQR windows.
HOST_CALIBRATED_FEATURES = (
    "cpu_usage_percent",
    "memory_percent",
    "nr_running_per_core",
    "involuntary_context_switch_rate",
    "disk_read_mb_s",
    "disk_write_mb_s",
    "io_latency",
)

# Deterministic Linux kernel guardrail thresholds: feature -> (comparator, threshold).
# Catches zero-at-rest kernel stalls, pressure stalls, resource leaks, thermal throttling,
# and single-feature faults regardless of random subspace sampling in IsolationForest.
KERNEL_GUARDRAIL_THRESHOLDS = {
    "uninterruptible_d_state_count":   ("ge", 2.0),
    "memory_psi_full_avg10":           ("ge", 2.0),
    "direct_reclaim_rate":             ("ge", 10.0),
    "swap_out_rate":                   ("ge", 2.0),
    "io_psi_full_avg10":               ("ge", 5.0),
    "zombie_process_count":            ("ge", 5.0),
    "thermal_throttling_events":       ("ge", 1.0),
    "nr_running_per_core":             ("ge", 4.0),
    "involuntary_context_switch_rate": ("ge", 12000.0),
    "cpu_iowait_time":                 ("ge", 20.0),
    "cpu_psi_some_avg10":              ("ge", 25.0),
    "major_page_fault_rate":           ("ge", 25.0),
    "io_psi_some_avg10":               ("ge", 20.0),
    "open_fds_gradient":               ("ge", 25.0),
    "cpu_frequency_deviation":         ("le", -600.0),
    "tcp_retrans_rate":                ("ge", 5.0),
}


def evaluate_kernel_guardrails(raw_features):
    """
    Deterministically evaluate Linux kernel stall, pressure, leak, thermal,
    and retransmission thresholds against a single raw feature mapping or Series.

    Returns
    -------
    dict with keys:
        triggered : bool
        violations : list[dict]  -- [{feature, value, comparator, threshold, ratio}]
        guardrail_score : float  -- negative anomaly_score (<= -0.15) if triggered else 0.0
    """
    if isinstance(raw_features, pd.DataFrame):
        row = raw_features.iloc[0].to_dict() if not raw_features.empty else {}
    elif isinstance(raw_features, pd.Series):
        row = raw_features.to_dict()
    else:
        row = dict(raw_features or {})

    violations = []
    for feat, (op, thresh) in KERNEL_GUARDRAIL_THRESHOLDS.items():
        raw_val = row.get(feat, 0.0)
        try:
            val = float(raw_val) if raw_val is not None else 0.0
        except (TypeError, ValueError):
            continue
        if pd.isna(val):
            continue

        if op == "ge" and val >= thresh:
            ratio = val / max(abs(thresh), 1e-9)
            violations.append({
                "feature": feat,
                "value": round(val, 4),
                "comparator": ">=",
                "threshold": thresh,
                "ratio": round(ratio, 4),
            })
        elif op == "le" and val <= thresh:
            ratio = abs(val) / max(abs(thresh), 1e-9)
            violations.append({
                "feature": feat,
                "value": round(val, 4),
                "comparator": "<=",
                "threshold": thresh,
                "ratio": round(ratio, 4),
            })

    # Combined single D-state task + elevated I/O stall/wait check
    try:
        d_state = float(row.get("uninterruptible_d_state_count") or 0.0)
        io_psi_some = float(row.get("io_psi_some_avg10") or 0.0)
        iowait = float(row.get("cpu_iowait_time") or 0.0)
        if (
            d_state >= 1.0
            and (io_psi_some >= 5.0 or iowait >= 10.0)
            and not any(v["feature"] == "uninterruptible_d_state_count" for v in violations)
        ):
            violations.append({
                "feature": "uninterruptible_d_state_count",
                "value": round(d_state, 4),
                "comparator": ">=",
                "threshold": 1.0,
                "ratio": round(max(io_psi_some / 5.0, iowait / 10.0), 4),
            })
    except (TypeError, ValueError):
        pass

    if not violations:
        return {"triggered": False, "violations": [], "guardrail_score": 0.0}

    violations.sort(key=lambda item: item["ratio"], reverse=True)
    max_ratio = violations[0]["ratio"]
    # Calibrate negative anomaly score in [-0.35, -0.15] matching IsolationForest scale
    # consumed by llm_layer.py and dashboard/data_provider.py.
    guardrail_score = -min(0.35, max(0.15, 0.08 + 0.07 * max_ratio))
    return {
        "triggered": True,
        "violations": violations,
        "guardrail_score": round(float(guardrail_score), 4),
    }

# layer1_sys column -> ML feature, taken as the latest value
_LATEST_VALUE_FEATURES = {
    "nr_running_per_core": "nr_running_per_core",
    "involuntary_context_switch_rate": "involuntary_context_switch_rate",
    "uninterruptible_d_state_count": "uninterruptible_d_state_count",
    "cpu_usage_percent": "cpu_usage_percent",
    "cpu_iowait_percent": "cpu_iowait_time",
    "cpu_psi_some_avg10": "cpu_psi_some_avg10",
    "memory_percent": "memory_percent",
    "memory_psi_full_avg10": "memory_psi_full_avg10",
    "direct_reclaim_rate": "direct_reclaim_rate",
    "major_page_fault_rate": "major_page_fault_rate",
    "swap_out_rate": "swap_out_rate",
    "disk_read_mb_s": "disk_read_mb_s",
    "disk_write_mb_s": "disk_write_mb_s",
    "io_latency": "io_latency",
    "io_psi_some_avg10": "io_psi_some_avg10",
    "io_psi_full_avg10": "io_psi_full_avg10",
    "zombie_processes": "zombie_process_count",
    "thermal_throttling_events": "thermal_throttling_events",
    "tcp_retrans_rate": "tcp_retrans_rate",
}

# layer1_sys column -> ML feature, as change per second between the last two rows
_GRADIENT_FEATURES = {
    "cpu_usage_percent": "cpu_usage_percent_gradient",
    "memory_percent": "memory_percent_gradient",
    "system_open_fds": "open_fds_gradient",
    "num_threads": "thread_count_gradient",
}

# layer1_sys column -> ML feature, as (latest value - 120-row rolling mean)
_DEVIATION_FEATURES = {
    "cpu_freq": "cpu_frequency_deviation",
}

# NOTE: On macOS many Linux-only columns (nr_running_per_core, PSI, vmstat,
# etc.) are always NULL.  We no longer filter rows by a "ready marker"
# column because that would exclude every row on non-Linux platforms.
# NULLs are safely coerced to 0.0 via pd.to_numeric + fillna downstream.


def _to_epoch_seconds(ts_value):
    epoch = to_utc_epoch(ts_value)
    return epoch if epoch is not None else float("nan")


def extract_and_engineer_sys(db_path, window_size=120, coerce_nulls=True, max_gap_sec=MAX_SYS_GAP_SEC):
    source_cols = sorted(set(_LATEST_VALUE_FEATURES) | set(_GRADIENT_FEATURES) | set(_DEVIATION_FEATURES))
    # ORDER BY id (insert order), not timestamp: a backwards clock jump (NTP)
    # would otherwise shuffle the rows.
    query = f"""
        SELECT id, timestamp, {', '.join(source_cols)}
        FROM layer1_sys
        ORDER BY id DESC
        LIMIT ?
    """

    conn = sqlite3.connect(db_path)
    try:
        conn.execute("PRAGMA journal_mode=WAL")
        df_sys = pd.read_sql_query(query, conn, params=(window_size,))
    finally:
        conn.close()

    if len(df_sys) < 2:
        return pd.DataFrame()

    # Data comes back newest-first (DESC); flip to chronological order so
    # diff()/rolling() see the correct time direction and .iloc[-1] is "now".
    df_sys = df_sys.iloc[::-1].reset_index(drop=True)

    # Restrict 2-row gradients and rolling cpu_freq baseline to contiguous session rows
    epochs = [to_utc_epoch(ts) for ts in df_sys["timestamp"]]
    start_idx = contiguous_suffix_start_index(epochs, max_gap_sec=max_gap_sec)
    if start_idx > 0:
        df_sys = df_sys.iloc[start_idx:].reset_index(drop=True)
        epochs = epochs[start_idx:]

    if len(df_sys) < 2:
        return pd.DataFrame()

    # All-NULL columns load as dtype=object with None; coerce to numeric (NaN).
    for col in source_cols:
        df_sys[col] = pd.to_numeric(df_sys[col], errors='coerce')

    features = {}

    for src, name in _LATEST_VALUE_FEATURES.items():
        features[name] = df_sys[src].iloc[-1]

    # Gradients are per SECOND, using the real gap between the last two rows.
    # Rows are ~1.2-1.5 s apart (work + 1 s sleep), not exactly 1 s.
    gap = (
        (epochs[-1] - epochs[-2])
        if (epochs[-1] is not None and epochs[-2] is not None)
        else float("nan")
    )
    for src, name in _GRADIENT_FEATURES.items():
        change = df_sys[src].iloc[-1] - df_sys[src].iloc[-2]
        features[name] = change / gap if (math.isfinite(gap) and gap > 0) else float("nan")

    for src, name in _DEVIATION_FEATURES.items():
        rolling_baseline = df_sys[src].rolling(window=120, min_periods=1).mean()
        features[name] = df_sys[src].iloc[-1] - rolling_baseline.iloc[-1]

    # Single-row frame [1, 24] in the fixed ML_FEATURES order.
    # At runtime inference (coerce_nulls=True), optional missing counters default to 0.0.
    # During strict Linux baseline collection (coerce_nulls=False), NULL /proc columns
    # remain NaN so i_forest_train.py blocks incomplete or non-Linux training sets.
    sys_vec = pd.DataFrame([{name: features[name] for name in ML_FEATURES}]).astype(float)
    if coerce_nulls:
        sys_vec = sys_vec.fillna(0.0)
    else:
        non_proc_cols = [c for c in ML_FEATURES if c not in PROC_ML_FEATURES]
        sys_vec[non_proc_cols] = sys_vec[non_proc_cols].fillna(0.0)
    sys_vec = sys_vec.round(4)
    sys_vec['timestamp'] = df_sys['timestamp'].iloc[-1]   # metadata, not a feature
    sys_vec.attrs['sys_id'] = int(df_sys['id'].iloc[-1])
    return sys_vec

def extract_and_engineer_processes(db_path, window_size=24, max_gap_sec=MAX_PROC_GAP_SEC):

    query = """
            SELECT timestamp,
            cpu_1_pid, cpu_1_ppid, cpu_1_name, cpu_1_status, cpu_1_cpu_peak, 
            cpu_2_pid, cpu_2_ppid, cpu_2_name, cpu_2_status, cpu_2_cpu_peak,
            cpu_3_pid, cpu_3_ppid, cpu_3_name, cpu_3_status, cpu_3_cpu_peak,
            cpu_4_pid, cpu_4_ppid, cpu_4_name, cpu_4_status, cpu_4_cpu_peak,
            cpu_5_pid, cpu_5_ppid, cpu_5_name, cpu_5_status, cpu_5_cpu_peak,    
            ram_1_pid, ram_1_ppid, ram_1_name, ram_1_status, ram_1_peak, ram_1_open_fds,
            ram_2_pid, ram_2_ppid, ram_2_name, ram_2_status, ram_2_peak, ram_2_open_fds,
            ram_3_pid, ram_3_ppid, ram_3_name, ram_3_status, ram_3_peak, ram_3_open_fds,
            ram_4_pid, ram_4_ppid, ram_4_name, ram_4_status, ram_4_peak, ram_4_open_fds,
            ram_5_pid, ram_5_ppid, ram_5_name, ram_5_status, ram_5_peak, ram_5_open_fds

            FROM layer2_proc
            ORDER BY id DESC
            LIMIT ?
        """
    
    conn = sqlite3.connect(db_path)
    try:
        conn.execute("PRAGMA journal_mode=WAL")
        df_raw = pd.read_sql_query(query, conn, params=(window_size,))
    finally:
        conn.close()

    if df_raw.empty:
        return pd.DataFrame()

    df_raw = df_raw.iloc[::-1].reset_index(drop=True)
    proc_epochs = [to_utc_epoch(ts) for ts in df_raw["timestamp"]]
    proc_start_idx = contiguous_suffix_start_index(proc_epochs, max_gap_sec=max_gap_sec)
    if proc_start_idx >= len(df_raw):
        return pd.DataFrame()
    if proc_start_idx > 0:
        df_raw = df_raw.iloc[proc_start_idx:].reset_index(drop=True)

    latest_proc_ts = df_raw["timestamp"].iloc[-1]

    cols = ['cpu_1_pid', 'cpu_1_ppid', 'cpu_1_name', 'cpu_1_status', 'cpu_1_cpu_peak',
           'cpu_2_pid', 'cpu_2_ppid', 'cpu_2_name', 'cpu_2_status', 'cpu_2_cpu_peak',
           'cpu_3_pid', 'cpu_3_ppid', 'cpu_3_name', 'cpu_3_status', 'cpu_3_cpu_peak',
           'cpu_4_pid', 'cpu_4_ppid', 'cpu_4_name', 'cpu_4_status', 'cpu_4_cpu_peak',
           'cpu_5_pid', 'cpu_5_ppid', 'cpu_5_name', 'cpu_5_status', 'cpu_5_cpu_peak',
           'ram_1_pid', 'ram_1_ppid', 'ram_1_name', 'ram_1_status', 'ram_1_peak', 'ram_1_open_fds',
           'ram_2_pid', 'ram_2_ppid', 'ram_2_name', 'ram_2_status', 'ram_2_peak', 'ram_2_open_fds',
           'ram_3_pid', 'ram_3_ppid', 'ram_3_name', 'ram_3_status', 'ram_3_peak', 'ram_3_open_fds',
           'ram_4_pid', 'ram_4_ppid', 'ram_4_name', 'ram_4_status', 'ram_4_peak', 'ram_4_open_fds',
           'ram_5_pid', 'ram_5_ppid', 'ram_5_name', 'ram_5_status', 'ram_5_peak', 'ram_5_open_fds']

    flat_proc_dict = {}

    # Names and statuses are text. Before, they were coerced to numbers too,
    # so every process name in the metadata became 0.0.
    text_cols = [col for col in cols if col.endswith('_name') or col.endswith('_status')]
    numeric_cols = [col for col in cols if col not in text_cols]

    for col in numeric_cols:
        if col in df_raw.columns:
            df_raw[col] = pd.to_numeric(df_raw[col], errors='coerce').fillna(0.0)

    df_raw = df_raw.copy()
    for col in numeric_cols:
            df_raw[f'{col}_gradient'] = df_raw[col].diff(periods=1).fillna(0.0)
    
    for col in numeric_cols:
        flat_proc_dict[f'{col}_gradient'] = round(df_raw[f'{col}_gradient'].iloc[-1], 2)
        flat_proc_dict[f'{col}'] = round(df_raw[f'{col}'].iloc[-1], 2)

    for col in text_cols:
        flat_proc_dict[col] = df_raw[col].iloc[-1]

    
    proc_vec = pd.DataFrame([flat_proc_dict])
    proc_vec.attrs["has_timestamp"] = True
    proc_vec.attrs["timestamp"] = latest_proc_ts
    # Return single row vector for cpu and ram
    # print(proc_vec)
    return proc_vec

#   Separates the Isolation Forest input (the 24 ML_FEATURES) from
#   human-readable metadata. Process data is NOT an ML feature any more;
#   it is kept in the metadata for diagnosis after an anomaly is found.
    
def build_unified_vector(sys_vec, proc_vec, max_proc_lag_sec=MAX_PROC_LAG_SEC):

    ml_features_df = sys_vec[ML_FEATURES].astype(float)

    sys_ts = sys_vec['timestamp'].iloc[0]
    metadata_payload = {"timestamp": sys_ts}
    if "sys_id" in sys_vec.attrs:
        metadata_payload["sys_id"] = int(sys_vec.attrs["sys_id"])

    if proc_vec is None or proc_vec.empty:
        return ml_features_df, metadata_payload

    has_proc_ts = bool(proc_vec.attrs.get("has_timestamp")) or ("timestamp" in proc_vec.columns)
    if has_proc_ts:
        proc_ts = (
            proc_vec.attrs.get("timestamp")
            if proc_vec.attrs.get("has_timestamp")
            else proc_vec["timestamp"].iloc[0]
        )
        sys_epoch = to_utc_epoch(sys_ts)
        proc_epoch = to_utc_epoch(proc_ts)
        # Omit stale process metadata when layer2_proc timestamp is invalid or lags layer1_sys by >15s
        if proc_epoch is None or (sys_epoch is not None and (sys_epoch - proc_epoch) > max_proc_lag_sec):
            return ml_features_df, metadata_payload

    for col, value in proc_vec.iloc[0].to_dict().items():
        # a PID "gradient" has no meaning, skip it; never overwrite sys_vec timestamp
        if col == "timestamp" or col.endswith('_pid_gradient') or col.endswith('_ppid_gradient'):
            continue
        metadata_payload[col] = value

    return ml_features_df, metadata_payload



# NEW: FEATURE SCALING LAYER

# Placement in the pipeline (see docstrings below):

#   raw telemetry -> extract features -> gradients -> rolling averages ->
#   build_unified_vector() [concatenation + metadata removal] ->
#   >>> SCALING HAPPENS HERE <<< -> Isolation Forest
#
# RobustScaler is used (median/IQR-based) instead of StandardScaler or

# Metadata (PID, PPID, process name) is never touched — it was already stripped out by build_unified_vector() before this stage runs.


SCALER_SCHEMA_VERSION = 1
SCALER_FORMAT = "cognios.os_doctor.robust_scaler"


class JsonRobustScaler:
    """
    Portable JSON-backed RobustScaler replacement (pure NumPy, zero pickle/joblib dependency).

    Persists feature medians (`center_`), IQRs (`scale_`), ordered `feature_names_in_`,
    and IsolationForest `threshold_` / `offset_` metadata in a versioned JSON artifact.
    """

    def __init__(
        self,
        center: list[float],
        scale: list[float],
        feature_names: list[str] | None = None,
        *,
        threshold: float = 0.0,
        offset: float = 0.0,
    ):
        names = list(feature_names) if feature_names is not None else list(ML_FEATURES)
        self.center_ = np.asarray(center, dtype=np.float64)
        raw_scale = np.asarray(scale, dtype=np.float64)
        self.scale_ = np.where(raw_scale == 0.0, 1.0, raw_scale)
        self.n_features_in_ = int(len(self.center_))
        if len(self.scale_) != self.n_features_in_:
            raise ValueError(
                f"RobustScaler scale length ({len(self.scale_)}) != center length ({self.n_features_in_})."
            )
        if len(names) != self.n_features_in_:
            raise ValueError(
                f"RobustScaler feature_names length ({len(names)}) != center length ({self.n_features_in_})."
            )
        self.feature_names_in_ = np.asarray([str(f) for f in names], dtype=object)
        self.threshold_ = float(threshold)
        self.offset_ = float(offset)

    def transform(self, X) -> np.ndarray:
        arr = X.to_numpy(dtype=np.float64) if hasattr(X, "to_numpy") else np.asarray(X, dtype=np.float64)
        if arr.shape[-1] != self.n_features_in_:
            raise ValueError(
                f"Input has {arr.shape[-1]} features, expected {self.n_features_in_}."
            )
        safe_scale = np.where(self.scale_ == 0.0, 1.0, self.scale_)
        return (arr - self.center_) / safe_scale

    def to_dict(self) -> dict:
        return {
            "schema_version": SCALER_SCHEMA_VERSION,
            "format": SCALER_FORMAT,
            "type": "RobustScaler",
            "n_features_in": self.n_features_in_,
            "feature_names": [str(f) for f in self.feature_names_in_],
            "center": [float(v) for v in self.center_],
            "scale": [float(v) for v in self.scale_],
            "threshold": float(self.threshold_),
            "offset": float(self.offset_),
        }

    def save_json(self, scaler_path: str) -> None:
        parent = os.path.dirname(scaler_path)
        if parent:
            os.makedirs(parent, exist_ok=True)
        with open(scaler_path, "w", encoding="utf-8") as fh:
            json.dump(self.to_dict(), fh, indent=2)

    @classmethod
    def from_sklearn(
        cls,
        scaler,
        feature_names: list[str] | None = None,
        *,
        threshold: float = 0.0,
        offset: float = 0.0,
    ) -> "JsonRobustScaler":
        names = (
            list(feature_names)
            if feature_names is not None
            else (
                [str(f) for f in scaler.feature_names_in_]
                if hasattr(scaler, "feature_names_in_")
                else list(ML_FEATURES)
            )
        )
        return cls(
            center=scaler.center_.tolist(),
            scale=scaler.scale_.tolist(),
            feature_names=names,
            threshold=threshold,
            offset=offset,
        )

    @classmethod
    def load_json(cls, scaler_path: str) -> "JsonRobustScaler":
        with open(scaler_path, "r", encoding="utf-8") as fh:
            payload = json.load(fh)
        if not isinstance(payload, dict):
            raise ValueError(f"Invalid scaler JSON at '{scaler_path}': expected JSON object.")
        version = payload.get("schema_version")
        if version != SCALER_SCHEMA_VERSION:
            raise ValueError(
                f"Unsupported scaler schema_version={version!r} in '{scaler_path}' "
                f"(expected {SCALER_SCHEMA_VERSION})."
            )
        feature_names = payload.get("feature_names")
        if not isinstance(feature_names, list) or feature_names != ML_FEATURES:
            raise ValueError(
                f"Scaler feature_names mismatch in '{scaler_path}': expected {ML_FEATURES}, got {feature_names!r}."
            )
        center = payload.get("center")
        scale = payload.get("scale")
        if not isinstance(center, list) or not isinstance(scale, list):
            raise ValueError(f"Scaler '{scaler_path}' must contain 'center' and 'scale' lists.")
        return cls(
            center=center,
            scale=scale,
            feature_names=feature_names,
            threshold=float(payload.get("threshold", 0.0)),
            offset=float(payload.get("offset", 0.0)),
        )


def fit_and_save_scaler(
    ml_features_df,
    scaler_path,
    *,
    threshold: float = 0.0,
    offset: float = 0.0,
):
    """
    OFFLINE TRAINING ONLY.

    Fits a RobustScaler on the historical/offline training feature matrix
    and persists its medians, IQRs, feature names, and threshold metadata
    as a versioned JSON artifact (`scaler_*.json`). This is the ONLY place
    in the codebase where `.fit()` / `.fit_transform()` is called on the scaler.

    Parameters
    ----------
    ml_features_df : pd.DataFrame
        The full training-set numerical feature matrix (metadata already
        removed, as produced by build_unified_vector / concatenation of
        many historical ticks).
    scaler_path : str
        Where to persist the fitted JSON scaler.

    Returns
    -------
    scaler : JsonRobustScaler (fitted)
    ml_features_scaled_df : pd.DataFrame (scaled training features)
    """
    from sklearn.preprocessing import RobustScaler

    ml_features_df = ml_features_df[ML_FEATURES]   # fixed column order
    sk_scaler = RobustScaler()

    scaled_array = sk_scaler.fit_transform(ml_features_df.values)  # fit ONLY here

    ml_features_scaled_df = pd.DataFrame(
        scaled_array,
        columns=ml_features_df.columns,
        index=ml_features_df.index,
    )

    json_scaler = JsonRobustScaler.from_sklearn(
        sk_scaler,
        feature_names=ML_FEATURES,
        threshold=threshold,
        offset=offset,
    )
    json_scaler.save_json(scaler_path)

    return json_scaler, ml_features_scaled_df


def load_scaler(scaler_path) -> JsonRobustScaler:
    """
    INFERENCE / RUNTIME ONLY.

    Loads the previously fitted RobustScaler parameters from JSON (`scaler_*.json`)
    without `joblib.load`. Never fits. Raises a clear error if training hasn't
    happened yet or if the JSON schema is invalid.
    """
    if not os.path.exists(scaler_path):
        raise FileNotFoundError(
            f"No fitted scaler found at '{scaler_path}'. "
            "Run offline training (fit_and_save_scaler) before starting "
            "real-time inference."
        )
    return JsonRobustScaler.load_json(scaler_path)


def scale_features(ml_features_df, scaler):
    """
    Applies an already-fitted scaler to a feature matrix. Used both at the
    end of training (on validation data) and at every inference tick.
    Only ever calls `.transform()` — never `.fit()` or `.fit_transform()`.

    Metadata columns are never passed into this function; the caller is
    expected to pass only the output of build_unified_vector()'s
    ml_features_df, which already excludes PID/PPID/name columns.
    """
    ml_features_df = ml_features_df[ML_FEATURES]   # same order as at training time
    scaled_array = scaler.transform(ml_features_df.values)

    return pd.DataFrame(
        scaled_array,
        columns=ml_features_df.columns,
        index=ml_features_df.index,
    )

def _count_active_session_rows(
    db_path,
    *,
    min_sys_rows: int = 120,
    min_proc_rows: int = 24,
    max_stale_sec: float = MAX_SESSION_STALE_SEC,
    max_sys_gap_sec: float = MAX_SYS_GAP_SEC,
    max_proc_gap_sec: float = MAX_PROC_GAP_SEC,
    now=None,
) -> tuple[int, int]:
    """
    Count fresh contiguous active-session rows in layer1_sys and layer2_proc.
    Rejects stale sessions (>max_stale_sec old) and slices across stop/suspend gaps.
    """
    ref_now = time.time() if now is None else to_utc_epoch(now)
    if ref_now is None:
        return 0, 0

    conn = None
    try:
        conn = sqlite3.connect(db_path)
        conn.execute("PRAGMA journal_mode=WAL;")
        cursor = conn.cursor()
        sys_scan_limit = max(min_sys_rows, 600)
        cursor.execute(
            "SELECT timestamp FROM layer1_sys ORDER BY id DESC LIMIT ?;",
            (int(sys_scan_limit),),
        )
        sys_rows = [r[0] for r in cursor.fetchall()]

        cursor.execute(
            "SELECT timestamp FROM layer2_proc ORDER BY id DESC LIMIT ?;",
            (int(min_proc_rows),),
        )
        proc_rows = [r[0] for r in cursor.fetchall()]
    finally:
        if conn is not None:
            conn.close()

    # 1. layer1_sys active session count and session start anchor
    fresh_sys_count = 0
    session_start_epoch = None
    if sys_rows:
        sys_epochs = [to_utc_epoch(ts) for ts in reversed(sys_rows)]
        latest_sys_epoch = sys_epochs[-1]
        if latest_sys_epoch is not None and (ref_now - latest_sys_epoch) <= max_stale_sec:
            sys_cut = contiguous_suffix_start_index(sys_epochs, max_gap_sec=max_sys_gap_sec)
            if sys_cut < len(sys_epochs):
                contiguous_sys = sys_epochs[sys_cut:]
                fresh_sys_count = min(len(contiguous_sys), min_sys_rows)
                session_start_epoch = contiguous_sys[0]

    # 2. layer2_proc active session count (must belong to the active session and be contiguous)
    fresh_proc_count = 0
    if proc_rows and session_start_epoch is not None:
        proc_epochs = [to_utc_epoch(ts) for ts in reversed(proc_rows)]
        proc_cut = contiguous_suffix_start_index(proc_epochs, max_gap_sec=max_proc_gap_sec)
        if proc_cut < len(proc_epochs):
            # Allow 5s lead tolerance for Layer 2 sampling started alongside Layer 1
            active_proc = [
                ep for ep in proc_epochs[proc_cut:]
                if ep is not None and ep >= (session_start_epoch - 5.0)
            ]
            # During initial warm-up (< min_proc_rows) or if Layer 2 hasn't warmed up in this session,
            # also require the latest Layer 2 snapshot to be fresh if fewer than min_proc_rows exist.
            if active_proc:
                fresh_proc_count = len(active_proc)

    return fresh_sys_count, fresh_proc_count


def get_inference_payload_predict(db_path, scaler=None, now=None):
    """
    Centralized orchestration function called by the main daemon loop.
 
    CHANGED: now always returns the RAW (unscaled) feature frame alongside
    an optional SCALED one, instead of overwriting raw -> scaled in place.
    Callers that need raw values for storage/display (alerts, LLM layer)
    and callers that need scaled values for the model (Isolation Forest)
    both get what they need from a single call, with no ambiguity based
    on whether `scaler` was passed.
 
    Returns
    -------
    (ml_features_raw_df, ml_features_scaled_df, metadata)
        ml_features_scaled_df is None if no scaler was provided.
    """
    try:
        row_count_layer1, row_count_layer2 = _count_active_session_rows(db_path, now=now)
        if row_count_layer1 < 120 or row_count_layer2 < 24:
            print(f"Pipeline Warm-up Phase: {row_count_layer1}/120 records collected. Skipping tick.")
            print(f"Pipeline Warm-up Phase: {row_count_layer2}/24 records collected. Skipping tick.")
            return None, None, None
    except sqlite3.Error as e:
        print(f"Database error during warm-up check: {e}")
        return None, None, None
 
    try:
        sys_vec = extract_and_engineer_sys(db_path)
        proc_vec = extract_and_engineer_processes(db_path)
 
        if sys_vec.empty:
            print("Warning: System feature vector returned an empty frame. Skipping inference.")
            return None, None, None
 
        # Raw features, kept as-is — this is what gets stored/displayed.
        # build_unified_vector omits process metadata if proc_vec is empty or lags sys_vec by >15s.
        ml_features_raw_df, metadata = build_unified_vector(sys_vec, proc_vec)
 
        # Scaled features, computed into a SEPARATE frame — raw is never
        # mutated, so callers can't accidentally lose it.
        ml_features_scaled_df = None
        if scaler is not None:
            ml_features_scaled_df = scale_features(ml_features_raw_df, scaler)
 
        return ml_features_raw_df, ml_features_scaled_df, metadata
    except Exception as e:
        print(f"Critical error during feature engineering pipeline orchestration: {e}")
        return None, None, None

def get_inference_payload_train(db_path, scaler=None, coerce_nulls=False, now=None):
    # Run safety check to ensure active session has enough fresh contiguous data
    # We need a minimum of 120 rows (~120 seconds) of system metrics and 24 process snapshots
    try:
        row_count_layer1, row_count_layer2 = _count_active_session_rows(db_path, now=now)
        if row_count_layer1 < 120 or row_count_layer2 < 24:
            print(f"Pipeline Warm-up Phase: {row_count_layer1}/120 records collected. Skipping tick.")
            print(f"Pipeline Warm-up Phase: {row_count_layer2}/24 records collected. Skipping tick.")
            return None, None
    except sqlite3.Error as e:
        print(f"Database error during warm-up check: {e}")
        return None, None

    # Sequential execution 
    try:
        # 1. Fetch system vector (preserve NULL /proc columns by default during training collection)
        sys_vec = extract_and_engineer_sys(db_path, coerce_nulls=coerce_nulls)
        
        # 2. Fetch process vectors 
        proc_vec = extract_and_engineer_processes(db_path)
        
        # 3. Check for empty system vector before stitching to prevent concat failures
        if sys_vec.empty:
            print("Warning: System feature vector returned an empty frame. Skipping inference.")
            return None, None
            
        # 4. Consolidate and strip metadata (omitting stale layer2_proc metadata if >15s behind)
        ml_features_df, metadata = build_unified_vector(sys_vec, proc_vec)

        # NEW: 5. Scale numerical features only (transform-only, no fit)
        if scaler is not None:
            ml_features_df = scale_features(ml_features_df, scaler)
        
        return ml_features_df, metadata

    except Exception as e:
        print(f"Critical error during feature engineering pipeline orchestration: {e}")
        return None, None

if __name__ == "__main__":
    features, metadata = get_inference_payload_train(DB_PATH)
    if features is not None:
        print(features.T)