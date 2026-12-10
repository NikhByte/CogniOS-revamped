"""Isolation Forest anomaly prediction for OS Doctor — workload-aware with rolling IQR & kernel guardrails."""
from collections import deque
import hashlib
import json
import logging
import os
import sqlite3
import threading
import time
import types

import numpy as np
import pandas as pd
import sklearn

import config
from config import ALERTS_TABLE_NAME, ANOMALY_CHECK_INTERVAL_SEC, DB_PATH, WORKLOADS
from focusos.kernel import get_rust_kernel
from os_doctor import alerts_db
from os_doctor.alerts_db import write_to_alerts_table
from os_doctor.featuring import (
    HOST_CALIBRATED_FEATURES,
    ML_FEATURES,
    StatefulKernelGuardrails,
    evaluate_kernel_guardrails,
    get_inference_payload_predict,
    load_scaler,
)
from os_doctor.i_forest_train import (
    MANIFEST_FILENAME,
    MANIFEST_SCHEMA_VERSION,
    MIN_TRAINING_ROWS,
    extract_isolation_forest_tables,
    fit_and_export_from_dataframe,
)
from os_doctor.os_doctor_db import (
    get_host_reservoir_count,
    load_calibrator_state,
    load_host_reservoir_dataframe,
    persist_host_tick_and_calibrator_state,
    save_calibrator_state,
    update_refit_metadata,
)

logger = logging.getLogger("os_doctor.predict")

_HOST_CALIBRATED_INDICES = tuple(ML_FEATURES.index(f) for f in HOST_CALIBRATED_FEATURES)
_HOST_CALIBRATED_INDICES_ARR = np.array(_HOST_CALIBRATED_INDICES, dtype=np.intp)
_HOST_SCALE_FLOORS = np.array(
    [
        1.5,   # cpu_usage_percent
        2.0,   # memory_percent
        0.10,  # nr_running_per_core
        25.0,  # involuntary_context_switch_rate
        0.25,  # disk_read_mb_s
        0.25,  # disk_write_mb_s
        0.25,  # io_latency
    ],
    dtype=np.float64,
)
_CPU_USAGE_IDX = ML_FEATURES.index("cpu_usage_percent")
_MEMORY_PCT_IDX = ML_FEATURES.index("memory_percent")
_ML_FEATURES_TUPLE = tuple(ML_FEATURES)


def _numpy_compute_score_samples(
    X: np.ndarray,
    c_left: np.ndarray,
    c_right: np.ndarray,
    t_feat: np.ndarray,
    t_thresh: np.ndarray,
    t_contrib: np.ndarray,
    t_idx: np.ndarray,
    max_depth: int,
    denom: float,
) -> np.ndarray:
    """Vectorized NumPy tree traversal matching sklearn IsolationForest float32 thresholds."""
    if denom == 0.0:
        return np.full(X.shape[0], 0.5, dtype=np.float64)
    X_f32 = X if X.dtype == np.float32 else X.astype(np.float32)
    n_samples = X_f32.shape[0]
    n_trees = t_idx.shape[0]
    if n_samples == 1:
        xr = X_f32[0]
        nodes = np.zeros(n_trees, dtype=np.intp)
        for _ in range(max_depth):
            f_i = t_feat[t_idx, nodes]
            active = f_i >= 0
            if not active.any():
                break
            safe_f = np.where(active, f_i, 0)
            go_l = xr[safe_f] <= t_thresh[t_idx, nodes]
            nodes = np.where(
                active,
                np.where(go_l, c_left[t_idx, nodes], c_right[t_idx, nodes]),
                nodes,
            )
        return np.array([2.0 ** (-float(np.sum(t_contrib[t_idx, nodes])) / denom)], dtype=np.float64)

    row_idx = np.arange(n_samples, dtype=np.intp)[:, None]
    tree_grid = t_idx[None, :]
    nodes = np.zeros((n_samples, n_trees), dtype=np.intp)
    for _ in range(max_depth):
        f_i = t_feat[tree_grid, nodes]
        active = f_i >= 0
        if not active.any():
            break
        safe_f = np.where(active, f_i, 0)
        go_l = X_f32[row_idx, safe_f] <= t_thresh[tree_grid, nodes]
        nodes = np.where(
            active,
            np.where(go_l, c_left[tree_grid, nodes], c_right[tree_grid, nodes]),
            nodes,
        )
    depths = np.sum(t_contrib[tree_grid, nodes], axis=1)
    return 2.0 ** (-depths / denom)


class JsonIsolationForest:
    """Zero-pickle IsolationForest runtime loaded from JSON and executed in Rust or NumPy."""

    def __init__(self, json_path: str, manifest_entry: dict | None = None):
        self.json_path = json_path
        entry = manifest_entry if isinstance(manifest_entry, dict) else None
        self.n_features_in_ = int(entry["n_features_in"]) if entry and "n_features_in" in entry else len(ML_FEATURES)
        self.offset_ = float(entry["offset"]) if entry and "offset" in entry else -0.5
        self.threshold_ = float(entry["threshold"]) if entry and "threshold" in entry else 0.0
        self.max_samples_ = int(entry["max_samples"]) if entry and "max_samples" in entry else 256
        self._max_samples = self.max_samples_
        self.contamination = float(entry["contamination"]) if entry and "contamination" in entry else 0.002

        self._rust_forest = None
        rk = get_rust_kernel()
        if rk is not None and hasattr(rk, "RustIsolationForest") and hasattr(rk.RustIsolationForest, "from_json_file"):
            try:
                self._rust_forest = rk.RustIsolationForest.from_json_file(json_path)
                self.offset_ = float(self._rust_forest.offset)
                self.n_features_in_ = int(self._rust_forest.n_features)
            except Exception:
                self._rust_forest = None

        self._tables_loaded = False
        self._c_left = None
        self._c_right = None
        self._t_feat = None
        self._t_thresh = None
        self._t_contrib = None
        self._t_idx = None
        self._max_depth = 0
        self._denom = 1.0
        self._fast_scoring_bound = True

        if self._rust_forest is None:
            self._ensure_numpy_tables()

    @classmethod
    def from_json_file(cls, json_path: str, manifest_entry: dict | None = None) -> "JsonIsolationForest":
        return cls(json_path, manifest_entry=manifest_entry)

    def _ensure_numpy_tables(self) -> None:
        if self._tables_loaded:
            return
        with open(self.json_path, "r", encoding="utf-8") as fh:
            payload = json.load(fh)
        n_trees = int(payload["n_trees"])
        max_nodes = int(payload["max_nodes"])
        self._max_depth = int(payload.get("max_depth", max_nodes))
        self.n_features_in_ = int(payload.get("n_features_in", len(ML_FEATURES)))
        self.max_samples_ = int(payload.get("max_samples", self.max_samples_))
        self._max_samples = self.max_samples_
        self.contamination = float(payload.get("contamination", self.contamination))
        self._denom = float(payload["denom"])
        self.offset_ = float(payload["offset"])
        self.threshold_ = float(payload.get("model_threshold", self.threshold_))

        c_left = np.zeros((n_trees, max_nodes), dtype=np.intp)
        c_right = np.zeros((n_trees, max_nodes), dtype=np.intp)
        t_feat = np.full((n_trees, max_nodes), -2, dtype=np.intp)
        t_thresh = np.zeros((n_trees, max_nodes), dtype=np.float64)
        t_contrib = np.zeros((n_trees, max_nodes), dtype=np.float64)

        for i, tr in enumerate(payload["trees"]):
            nc = len(tr["cl"])
            c_left[i, :nc] = tr["cl"]
            c_right[i, :nc] = tr["cr"]
            t_feat[i, :nc] = tr["f"]
            t_thresh[i, :nc] = tr["t"]
            t_contrib[i, :nc] = tr["c"]

        self._c_left = c_left
        self._c_right = c_right
        self._t_feat = t_feat
        self._t_thresh = t_thresh
        self._t_contrib = t_contrib
        self._t_idx = np.arange(n_trees, dtype=np.intp)
        self._tables_loaded = True

    def _compute_score_samples(self, X, subsample_features=False):
        arr = np.asarray(X, dtype=np.float64)
        if arr.ndim == 1:
            arr = arr.reshape(1, -1)
        rf = self._rust_forest
        if rf is not None and get_rust_kernel() is not None and arr.shape[1] == self.n_features_in_ and np.isfinite(arr).all():
            if arr.shape[0] == 1:
                row_f64 = np.ascontiguousarray(arr[0], dtype="<f8")
                return np.array([rf.compute_score_sample_row_rs(row_f64.tobytes())], dtype=np.float64)
            flat_f64 = np.ascontiguousarray(arr, dtype="<f8")
            df_scores = np.asarray(rf.decision_function_batch_rs(flat_f64.tobytes(), int(arr.shape[0])), dtype=np.float64)
            return -(df_scores + self.offset_)
        self._ensure_numpy_tables()
        return _numpy_compute_score_samples(
            arr,
            self._c_left,
            self._c_right,
            self._t_feat,
            self._t_thresh,
            self._t_contrib,
            self._t_idx,
            self._max_depth,
            self._denom,
        )

    def score_samples(self, X) -> np.ndarray:
        return -self._compute_score_samples(X, False)

    def decision_function(self, X) -> np.ndarray:
        arr = np.asarray(X, dtype=np.float64)
        if arr.ndim == 1:
            arr = arr.reshape(1, -1)
        rf = self._rust_forest
        if rf is not None and get_rust_kernel() is not None and arr.shape[1] == self.n_features_in_ and np.isfinite(arr).all():
            if arr.shape[0] == 1:
                row_f64 = np.ascontiguousarray(arr[0], dtype="<f8")
                return np.array([rf.decision_function_row_rs(row_f64.tobytes())], dtype=np.float64)
            flat_f64 = np.ascontiguousarray(arr, dtype="<f8")
            return np.asarray(rf.decision_function_batch_rs(flat_f64.tobytes(), int(arr.shape[0])), dtype=np.float64)
        return self.score_samples(arr) - self.offset_

    def predict(self, X) -> np.ndarray:
        return np.where(self.decision_function(X) < 0.0, -1, 1)


def _bind_fast_single_row_scoring(model) -> None:
    """
    Accelerate 100-tree IsolationForest leaf-depth traversal via Rust PyO3
    (`RustIsolationForest`) with automatic NumPy vectorized fallback when
    `force_python_fallback()` is active, preserving ~3e-16 parity with sklearn.
    """
    orig_compute = getattr(model, "_compute_score_samples", None)
    if orig_compute is None or getattr(model, "_fast_scoring_bound", False):
        return
    tables = extract_isolation_forest_tables(model)
    n_trees = tables["n_trees"]
    denom = tables["denom"]
    max_nodes = tables["max_nodes"]
    max_depth = tables["max_depth"]
    n_features_expected = tables["n_features_in"]
    c_left = tables["c_left"]
    c_right = tables["c_right"]
    t_feat = tables["t_feat"]
    t_thresh = tables["t_thresh"]
    t_contrib = tables["t_contrib"]

    rust_forest = None
    rk = get_rust_kernel()
    if rk is not None and hasattr(rk, "RustIsolationForest") and n_features_expected > 0:
        try:
            rust_forest = rk.RustIsolationForest(
                np.ascontiguousarray(c_left, dtype="<i4").tobytes(),
                np.ascontiguousarray(c_right, dtype="<i4").tobytes(),
                np.ascontiguousarray(t_feat, dtype="<i4").tobytes(),
                np.ascontiguousarray(t_thresh, dtype="<f8").tobytes(),
                np.ascontiguousarray(t_contrib, dtype="<f8").tobytes(),
                int(n_trees),
                int(max_nodes),
                int(n_features_expected),
                float(denom),
                float(tables["offset"]),
            )
        except Exception:
            rust_forest = None
    model._rust_forest = rust_forest

    t_idx = np.arange(n_trees, dtype=np.intp)
    estimators_and_feats = tuple(zip(model.estimators_, model.estimators_features_))
    dpl = model._decision_path_lengths
    apl = model._average_path_length_per_tree

    def _fast_compute_score_samples(self, X, subsample_features):
        n_samples = X.shape[0]
        if n_samples == 1 and denom != 0.0 and np.isfinite(X).all():
            rf = getattr(self, "_rust_forest", None)
            if rf is not None and get_rust_kernel() is not None:
                row_f64 = np.ascontiguousarray(X[0], dtype="<f8")
                return np.array([rf.compute_score_sample_row_rs(row_f64.tobytes())], dtype=np.float64)
            return _numpy_compute_score_samples(
                X, c_left, c_right, t_feat, t_thresh, t_contrib, t_idx, max_depth, denom
            )
        if n_samples <= 32:
            depths = np.zeros(n_samples, dtype=np.float64, order="f")
            for tree_idx, (tree, features) in enumerate(estimators_and_feats):
                X_sub = X[:, features] if subsample_features else X
                leaves = tree.tree_.apply(X_sub)
                depths += dpl[tree_idx][leaves] + apl[tree_idx][leaves] - 1.0
            return 2.0 ** (-np.divide(depths, denom, out=np.ones_like(depths), where=denom != 0.0))
        return orig_compute(X, subsample_features)

    orig_score_samples = getattr(model, "score_samples", None)
    subsample_flag = bool(model._max_features != n_features_expected)

    def _fast_score_samples(self, X):
        if (
            type(X) is np.ndarray
            and X.ndim == 2
            and X.shape[0] == 1
            and X.shape[1] == n_features_expected
        ):
            rf = getattr(self, "_rust_forest", None)
            if rf is not None and get_rust_kernel() is not None and np.isfinite(X).all():
                row_f64 = np.ascontiguousarray(X[0], dtype="<f8")
                return np.array([-rf.compute_score_sample_row_rs(row_f64.tobytes())], dtype=np.float64)
            X_f32 = X if X.dtype == np.float32 else X.astype(np.float32)
            return -_fast_compute_score_samples(self, X_f32, subsample_flag)
        return orig_score_samples(X)

    model._compute_score_samples = types.MethodType(_fast_compute_score_samples, model)
    if orig_score_samples is not None and n_features_expected > 0:
        model.score_samples = types.MethodType(_fast_score_samples, model)
    model._fast_scoring_bound = True


class RollingIQRCalibrator:
    """
    Maintains a bounded per-workload window of healthy ticks to blend host-local
    medians and IQRs into RobustScaler centers/scales for host-dependent features
    (CPU, RAM, scheduler rate, disk throughput/latency).

    Offloads rolling quantile/IQR blending and bidirectional shrinkage math to
    `focusos_kernel.RustRollingIQRCalibrator` when active, with an exact pure-Python
    NumPy fallback matching within 1e-6.

    Optionally persists confirmed healthy host feature reservoirs (<= 1024 rows
    per workload) and rolling quantile state in SQLite (`os_doctor.db`) across restarts.

    Anomalous ticks (IsolationForest outliers or kernel guardrail violations) are
    strictly excluded from updating the window so active incidents never corrupt
    baseline centers.
    """

    def __init__(
        self,
        window_size: int | None = None,
        min_ticks: int | None = None,
        warmup_ticks: int | None = None,
        max_blend: float | None = None,
        *,
        db_path: str | None = None,
        reservoir_cap: int | None = None,
    ):
        self.window_size = int(
            window_size
            if window_size is not None
            else getattr(config, "OS_DOCTOR_ROLLING_WINDOW", 120)
        )
        self.min_ticks = int(
            min_ticks
            if min_ticks is not None
            else getattr(config, "OS_DOCTOR_ROLLING_MIN_TICKS", 5)
        )
        self.warmup_ticks = max(
            1,
            int(
                warmup_ticks
                if warmup_ticks is not None
                else getattr(config, "OS_DOCTOR_ROLLING_WARMUP_TICKS", 20)
            ),
        )
        self.max_blend = float(
            max_blend
            if max_blend is not None
            else getattr(config, "OS_DOCTOR_ROLLING_MAX_BLEND", 0.80)
        )
        self.db_path = db_path
        self.reservoir_cap = max(
            1,
            min(
                int(
                    reservoir_cap
                    if reservoir_cap is not None
                    else getattr(config, "OS_DOCTOR_RESERVOIR_CAP", 1024)
                ),
                1024,
            ),
        )
        self._lock = threading.RLock()
        self._persist_lock = threading.Lock()
        self._windows: dict[int, deque[np.ndarray]] = {
            wid: deque(maxlen=self.window_size) for wid in WORKLOADS
        }
        self._versions: dict[int, int] = {wid: 0 for wid in WORKLOADS}
        self._total_confirmed: dict[int, int] = {wid: 0 for wid in WORKLOADS}
        self._last_refit_epoch: dict[int, float] = {wid: 0.0 for wid in WORKLOADS}
        self._last_refit_row_count: dict[int, int] = {wid: 0 for wid in WORKLOADS}
        self._scale_cache: dict[tuple[int, int, int, int], tuple[np.ndarray, np.ndarray]] = {}

        self._rust_calibrator = None
        rk = get_rust_kernel()
        if rk is not None and hasattr(rk, "RustRollingIQRCalibrator"):
            try:
                self._rust_calibrator = rk.RustRollingIQRCalibrator(
                    self.window_size,
                    self.min_ticks,
                    self.warmup_ticks,
                    self.max_blend,
                    list(_HOST_CALIBRATED_INDICES),
                    [float(v) for v in _HOST_SCALE_FLOORS],
                    int(_CPU_USAGE_IDX),
                    int(_MEMORY_PCT_IDX),
                )
            except Exception:
                self._rust_calibrator = None

        if self.db_path:
            self.load_from_sqlite(self.db_path)

    def sample_count(self, workload_id: int) -> int:
        with self._lock:
            buf = self._windows.get(workload_id)
            return len(buf) if buf is not None else 0

    def total_confirmed_ticks(self, workload_id: int) -> int:
        with self._lock:
            return int(self._total_confirmed.get(workload_id, 0))

    def refit_metadata(self, workload_id: int) -> tuple[float, int]:
        with self._lock:
            return (
                float(self._last_refit_epoch.get(workload_id, 0.0)),
                int(self._last_refit_row_count.get(workload_id, 0)),
            )

    def mark_refit_completed(self, workload_id: int, refit_epoch: float, row_count: int) -> None:
        with self._persist_lock:
            with self._lock:
                self._last_refit_epoch[workload_id] = float(refit_epoch)
                self._last_refit_row_count[workload_id] = int(row_count)
                self.invalidate_cache(workload_id)
            if self.db_path:
                try:
                    update_refit_metadata(
                        self.db_path,
                        workload_id,
                        last_refit_epoch=refit_epoch,
                        last_refit_row_count=row_count,
                    )
                except Exception as exc:
                    logger.warning(f"[calibrator] Failed updating refit metadata for wid={workload_id}: {exc}")

    def invalidate_cache(self, workload_id: int | None = None) -> None:
        with self._lock:
            if workload_id is None:
                self._scale_cache.clear()
            else:
                for k in [k for k in self._scale_cache if k[0] == workload_id]:
                    self._scale_cache.pop(k, None)

    def quantile_summary(self, workload_id: int) -> dict | None:
        """Return {sample_count, q25, median, q75, iqr} for host-calibrated features."""
        with self._lock:
            if self._rust_calibrator is not None and get_rust_kernel() is not None:
                res = self._rust_calibrator.quantile_summary(int(workload_id))
                if res is None:
                    return None
                cnt, q25, med, q75, iqr = res
                return {
                    "sample_count": int(cnt),
                    "q25": [float(v) for v in q25],
                    "median": [float(v) for v in med],
                    "q75": [float(v) for v in q75],
                    "iqr": [float(v) for v in iqr],
                }
            buf = self._windows.get(workload_id)
            if not buf:
                return None
            hist = np.asarray(buf, dtype=np.float64)
            q25, med, q75 = np.percentile(hist, [25.0, 50.0, 75.0], axis=0)
            iqr = q75 - q25
            return {
                "sample_count": len(buf),
                "q25": [float(v) for v in q25],
                "median": [float(v) for v in med],
                "q75": [float(v) for v in q75],
                "iqr": [float(v) for v in iqr],
            }

    def load_from_sqlite(self, db_path: str | None = None) -> dict[int, int]:
        """Restore persisted rolling windows, quantile metadata, and confirmed tick counts from SQLite."""
        target_db = db_path or self.db_path
        if not target_db:
            return {}
        loaded_counts: dict[int, int] = {}
        try:
            persisted = load_calibrator_state(target_db)
        except Exception as exc:
            logger.warning(f"[calibrator] Failed loading SQLite calibrator state from '{target_db}': {exc}")
            return {}

        with self._lock:
            n_host = len(_HOST_CALIBRATED_INDICES)
            for wid, state in persisted.items():
                raw_rows = state.get("window") or []
                clean_rows = [
                    [float(x) for x in r]
                    for r in raw_rows
                    if isinstance(r, (list, tuple)) and len(r) == n_host
                ]
                buf = deque(maxlen=self.window_size)
                for r in clean_rows[-self.window_size:]:
                    buf.append(np.asarray(r, dtype=np.float64))
                self._windows[wid] = buf
                if self._rust_calibrator is not None:
                    self._rust_calibrator.load_window(int(wid), [r.tolist() for r in buf])
                self._total_confirmed[wid] = max(int(state.get("total_confirmed_ticks", 0)), len(buf))
                self._last_refit_epoch[wid] = float(state.get("last_refit_epoch", 0.0))
                self._last_refit_row_count[wid] = int(state.get("last_refit_row_count", 0))
                self._versions[wid] = self._versions.get(wid, 0) + 1
                self.invalidate_cache(wid)
                loaded_counts[wid] = len(buf)
        return loaded_counts

    def _snapshot_calibrator_payload(self, workload_id: int) -> tuple[list[list[float]], list[float], list[float], list[float], list[float], int, float, int]:
        """Snapshot rolling window, quantile summary, and refit metadata under `self._lock`."""
        with self._lock:
            buf = self._windows.get(workload_id)
            window_rows = [row.tolist() for row in buf] if buf else []
            summary = self.quantile_summary(workload_id)
            total_conf = self._total_confirmed.get(workload_id, len(window_rows))
            last_ep = self._last_refit_epoch.get(workload_id, 0.0)
            last_cnt = self._last_refit_row_count.get(workload_id, 0)
        if summary is None:
            q25 = med = q75 = iqr = []
        else:
            q25 = summary["q25"]
            med = summary["median"]
            q75 = summary["q75"]
            iqr = summary["iqr"]
        return window_rows, q25, med, q75, iqr, total_conf, last_ep, last_cnt

    def save_to_sqlite(self, workload_id: int, db_path: str | None = None) -> None:
        """Persist current rolling window and quantile summary for `workload_id` to SQLite."""
        target_db = db_path or self.db_path
        if not target_db:
            return
        with self._persist_lock:
            window_rows, q25, med, q75, iqr, total_conf, last_ep, last_cnt = self._snapshot_calibrator_payload(
                workload_id
            )
            save_calibrator_state(
                target_db,
                workload_id,
                window_rows=window_rows,
                q25=q25,
                median=med,
                q75=q75,
                iqr=iqr,
                total_confirmed_ticks=total_conf,
                last_refit_epoch=last_ep,
                last_refit_row_count=last_cnt,
            )

    def effective_center_and_scale(
        self,
        workload_id: int,
        scaler,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Return calibrated (center, scale) vectors in ML_FEATURES order."""
        with self._lock:
            ver = self._versions.get(workload_id, 0)
            use_rust = self._rust_calibrator is not None and get_rust_kernel() is not None
            cache_key = (workload_id, id(scaler), ver, int(use_rust))
            cached = self._scale_cache.get(cache_key)
            if cached is not None:
                return cached

            if isinstance(scaler, dict):
                raw_center = scaler["center"]
                raw_scale = scaler["scale"]
            else:
                raw_center = scaler.center_
                raw_scale = scaler.scale_

            buf = self._windows.get(workload_id)
            if buf is None or len(buf) < self.min_ticks:
                center = np.array(raw_center, dtype=np.float64, copy=True)
                scale = np.maximum(np.array(raw_scale, dtype=np.float64, copy=True), 1e-9)
                return center, scale

            if use_rust:
                c_list, s_list = self._rust_calibrator.effective_center_and_scale(
                    int(workload_id),
                    [float(v) for v in raw_center],
                    [float(v) for v in raw_scale],
                )
                center = np.asarray(c_list, dtype=np.float64)
                scale = np.asarray(s_list, dtype=np.float64)
            else:
                center = np.array(raw_center, dtype=np.float64, copy=True)
                scale = np.maximum(np.array(raw_scale, dtype=np.float64, copy=True), 1e-9)
                hist = np.asarray(buf, dtype=np.float64)
                alpha = min(self.max_blend, len(buf) / float(self.warmup_ticks))

                q25, host_med, q75 = np.percentile(hist, [25.0, 50.0, 75.0], axis=0)
                host_iqr = q75 - q25

                idx_arr = _HOST_CALIBRATED_INDICES_ARR
                center[idx_arr] = (1.0 - alpha) * center[idx_arr] + alpha * host_med
                blended_scale = (1.0 - alpha) * scale[idx_arr] + alpha * host_iqr
                # Allow bidirectional scale adaptation down to safe host noise floors
                scale[idx_arr] = np.maximum(blended_scale, _HOST_SCALE_FLOORS)

            # Evict prior cached entries for this workload_id
            for k in [k for k in self._scale_cache if k[0] == workload_id]:
                self._scale_cache.pop(k, None)
            self._scale_cache[cache_key] = (center, scale)
            return center, scale

    def transform(self, workload_id: int, raw_values: np.ndarray, scaler) -> np.ndarray:
        """Scale a (N, 24) raw array using host-calibrated RobustScaler parameters."""
        center, scale = self.effective_center_and_scale(workload_id, scaler)
        return (np.asarray(raw_values, dtype=np.float64) - center) / scale

    def record_healthy_tick(
        self,
        workload_id: int,
        raw_vector: np.ndarray,
        *,
        timestamp: str | None = None,
    ) -> bool:
        """
        Append a healthy tick to the workload's bounded rolling window.
        Rejects saturated CPU/RAM readings as an additional cold-start safeguard.
        When `db_path` is configured, also persists the 24-feature reservoir row
        (capped at <= 1024 rows/workload) and updated quantile state to SQLite.
        """
        vec = np.asarray(raw_vector, dtype=np.float64).reshape(-1)
        if not np.isfinite(vec).all():
            return False
        if vec[_CPU_USAGE_IDX] >= 95.0 or vec[_MEMORY_PCT_IDX] >= 93.0:
            return False

        if not self.db_path:
            with self._lock:
                if workload_id not in self._windows:
                    self._windows[workload_id] = deque(maxlen=self.window_size)
                self._windows[workload_id].append(vec[_HOST_CALIBRATED_INDICES_ARR].copy())
                if self._rust_calibrator is not None:
                    self._rust_calibrator.record_healthy_tick(int(workload_id), vec.tolist())
                self._versions[workload_id] = self._versions.get(workload_id, 0) + 1
                self._total_confirmed[workload_id] = self._total_confirmed.get(workload_id, 0) + 1
            return True

        with self._persist_lock:
            with self._lock:
                if workload_id not in self._windows:
                    self._windows[workload_id] = deque(maxlen=self.window_size)
                self._windows[workload_id].append(vec[_HOST_CALIBRATED_INDICES_ARR].copy())
                if self._rust_calibrator is not None:
                    self._rust_calibrator.record_healthy_tick(int(workload_id), vec.tolist())
                self._versions[workload_id] = self._versions.get(workload_id, 0) + 1
                self._total_confirmed[workload_id] = self._total_confirmed.get(workload_id, 0) + 1
                window_rows, q25, med, q75, iqr, total_conf, last_ep, last_cnt = self._snapshot_calibrator_payload(
                    workload_id
                )
            try:
                persist_host_tick_and_calibrator_state(
                    self.db_path,
                    workload_id,
                    vec.tolist(),
                    timestamp=timestamp,
                    max_rows=self.reservoir_cap,
                    window_rows=window_rows,
                    q25=q25,
                    median=med,
                    q75=q75,
                    iqr=iqr,
                    total_confirmed_ticks=total_conf,
                    last_refit_epoch=last_ep,
                    last_refit_row_count=last_cnt,
                )
            except Exception as exc:
                logger.warning(f"[calibrator] Failed persisting host tick for wid={workload_id}: {exc}")
        return True


class BackgroundHostRefitter:
    """
    Rate-limited background IsolationForest + RobustScaler refitter backed by
    persisted confirmed healthy host reservoirs in `os_doctor.db`.

    Once `>= min_rows` (default 256) confirmed healthy ticks accumulate for a workload,
    spawns a single background daemon thread per workload to:
      1. Fit a fresh RobustScaler + IsolationForest on the host reservoir (<= 1024 rows)
      2. Atomically export `scaler_*.json`, `iso_forest_*.json`, and `manifest.json`
      3. Load a fresh `JsonIsolationForest` (backed by `RustIsolationForest`) and `JsonRobustScaler`
      4. Atomically swap `models[workload_id]` under `models_lock` and invalidate calibrator caches
    """

    def __init__(
        self,
        *,
        os_doctor_db_path: str,
        models: dict[int, dict],
        calibrator: RollingIQRCalibrator,
        workloads_cfg: dict | None = None,
        models_lock=None,
        min_rows: int | None = None,
        cooldown_sec: float | None = None,
        min_new_rows: int | None = None,
    ):
        self.os_doctor_db_path = os_doctor_db_path
        self.models = models
        self.calibrator = calibrator
        self.workloads_cfg = workloads_cfg if workloads_cfg is not None else WORKLOADS
        self.models_lock = models_lock if models_lock is not None else threading.RLock()
        self.min_rows = max(
            MIN_TRAINING_ROWS,
            int(
                min_rows
                if min_rows is not None
                else getattr(config, "OS_DOCTOR_REFIT_MIN_ROWS", MIN_TRAINING_ROWS)
            ),
        )
        self.cooldown_sec = max(
            0.0,
            float(
                cooldown_sec
                if cooldown_sec is not None
                else getattr(config, "OS_DOCTOR_REFIT_COOLDOWN_SEC", 1800.0)
            ),
        )
        self.min_new_rows = max(
            1,
            int(
                min_new_rows
                if min_new_rows is not None
                else getattr(config, "OS_DOCTOR_REFIT_MIN_NEW_ROWS", 64)
            ),
        )
        self._state_lock = threading.Lock()
        self._in_flight: dict[int, threading.Thread] = {}
        self._refit_counts: dict[int, int] = {wid: 0 for wid in self.workloads_cfg}

    def refit_count(self, workload_id: int) -> int:
        with self._state_lock:
            return int(self._refit_counts.get(workload_id, 0))

    def should_refit(self, workload_id: int, *, now: float | None = None) -> bool:
        if workload_id not in self.workloads_cfg:
            return False
        now_ts = time.time() if now is None else float(now)
        last_epoch, last_row_count = self.calibrator.refit_metadata(workload_id)
        if last_epoch > 0.0 and (now_ts - last_epoch) < self.cooldown_sec:
            return False
        total_confirmed = self.calibrator.total_confirmed_ticks(workload_id)
        if last_row_count > 0 and (total_confirmed - last_row_count) < self.min_new_rows:
            return False
        reservoir_rows = get_host_reservoir_count(self.os_doctor_db_path, workload_id)
        return reservoir_rows >= self.min_rows

    def maybe_schedule_refit(self, workload_id: int, *, now: float | None = None) -> bool:
        """Schedule a non-blocking background refit if `workload_id` is eligible and not already running."""
        if not self.should_refit(workload_id, now=now):
            return False
        with self._state_lock:
            existing = self._in_flight.get(workload_id)
            if existing is not None and existing.is_alive():
                return False
            worker = threading.Thread(
                target=self._run_refit_worker,
                args=(int(workload_id),),
                name=f"os-doctor-refit-{workload_id}",
                daemon=True,
            )
            self._in_flight[workload_id] = worker
            worker.start()
            return True

    def _run_refit_worker(self, workload_id: int) -> None:
        try:
            wl = self.workloads_cfg[workload_id]
            df = load_host_reservoir_dataframe(
                self.os_doctor_db_path,
                workload_id,
                limit=self.calibrator.reservoir_cap,
            )
            if len(df) < self.min_rows:
                return

            fit_and_export_from_dataframe(
                workload_id,
                df,
                model_path=wl["model_path"],
                scaler_path=wl["scaler_path"],
                workload_name=wl["name"],
                min_rows=self.min_rows,
            )
            new_model, new_scaler, name = _load_workload_assets(
                workload_id, workloads_cfg=self.workloads_cfg
            )

            with self.models_lock:
                prev_gen = int(self.models.get(workload_id, {}).get("generation", 0))
                self.models[workload_id] = {
                    "model": new_model,
                    "scaler": new_scaler,
                    "name": name,
                    "generation": prev_gen + 1,
                }

            completed_at = time.time()
            total_confirmed = max(self.calibrator.total_confirmed_ticks(workload_id), len(df))
            self.calibrator.mark_refit_completed(workload_id, completed_at, total_confirmed)
            with self._state_lock:
                self._refit_counts[workload_id] = self._refit_counts.get(workload_id, 0) + 1
            logger.info(
                f"[refit] Atomically swapped host-adapted model+scaler for '{name}' "
                f"(wid={workload_id}, reservoir_rows={len(df)}, generation={prev_gen + 1})."
            )
        except Exception as exc:
            logger.warning(f"[refit] Background refit failed for workload_id={workload_id}: {exc}")
        finally:
            with self._state_lock:
                cur = self._in_flight.get(workload_id)
                if cur is threading.current_thread():
                    self._in_flight.pop(workload_id, None)

    def wait_for_pending(self, timeout: float = 30.0) -> None:
        """Wait for any in-flight background refit threads to finish."""
        deadline = time.monotonic() + max(0.0, float(timeout))
        while True:
            with self._state_lock:
                threads = [t for t in self._in_flight.values() if t.is_alive()]
            if not threads:
                return
            remaining = deadline - time.monotonic()
            if remaining <= 0.0:
                return
            threads[0].join(timeout=min(remaining, 0.5))


def _compute_file_sha256(path: str) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            digest.update(chunk)
    return digest.hexdigest()


def verify_forest_manifest_entry(model_path: str, workload_id: int, workload_name: str) -> dict:
    """
    Validate manifest.json metadata for a JSON IsolationForest model before loading.

    Checks schema_version, pinned scikit-learn version match, feature ordering/count,
    and SHA-256 digest integrity so mismatched or tampered artifacts never load silently.
    """
    manifest_path = os.path.join(os.path.dirname(os.path.abspath(model_path)), MANIFEST_FILENAME)
    if not os.path.exists(manifest_path):
        raise FileNotFoundError(
            f"Missing OS Doctor forest manifest at '{manifest_path}' for workload '{workload_name}'."
        )

    with open(manifest_path, "r", encoding="utf-8") as fh:
        manifest = json.load(fh)

    if not isinstance(manifest, dict):
        raise ValueError(f"Invalid OS Doctor forest manifest at '{manifest_path}': expected JSON object.")

    version = manifest.get("schema_version")
    if version != MANIFEST_SCHEMA_VERSION:
        raise ValueError(
            f"Unsupported forest manifest schema_version={version!r} in '{manifest_path}' "
            f"(expected {MANIFEST_SCHEMA_VERSION})."
        )

    models_map = manifest.get("models")
    model_file = os.path.basename(model_path)
    if not isinstance(models_map, dict) or model_file not in models_map:
        raise ValueError(
            f"Model '{model_file}' (workload_id={workload_id}, '{workload_name}') is missing from '{manifest_path}'."
        )

    entry = models_map[model_file]
    if not isinstance(entry, dict):
        raise ValueError(f"Invalid manifest entry for '{model_file}' in '{manifest_path}'.")

    expected_sklearn = entry.get("sklearn_version")
    runtime_sklearn = str(sklearn.__version__)
    if expected_sklearn != runtime_sklearn:
        raise ValueError(
            f"scikit-learn version mismatch for '{model_file}': manifest pins "
            f"{expected_sklearn!r}, runtime has {runtime_sklearn!r}. Re-export OS Doctor models."
        )

    feat_names = entry.get("feature_names")
    n_features = entry.get("n_features_in")
    if feat_names != ML_FEATURES or n_features != len(ML_FEATURES):
        raise ValueError(
            f"Feature schema mismatch in manifest for '{model_file}': expected {len(ML_FEATURES)} "
            f"ML_FEATURES, got n_features_in={n_features!r}."
        )

    expected_sha = entry.get("sha256")
    actual_sha = _compute_file_sha256(model_path)
    if not expected_sha or expected_sha != actual_sha:
        raise ValueError(
            f"SHA-256 digest mismatch for '{model_file}': manifest has {expected_sha!r}, "
            f"disk file has {actual_sha!r}."
        )

    json_file = entry.get("json_file")
    if json_file:
        json_path = os.path.join(os.path.dirname(os.path.abspath(model_path)), json_file)
        if os.path.exists(json_path):
            expected_json_sha = entry.get("json_sha256")
            actual_json_sha = _compute_file_sha256(json_path)
            if not expected_json_sha or expected_json_sha != actual_json_sha:
                raise ValueError(
                    f"SHA-256 digest mismatch for '{json_file}': manifest has {expected_json_sha!r}, "
                    f"disk file has {actual_json_sha!r}."
                )

    return entry


def _load_workload_assets(workload_id: int, workloads_cfg: dict | None = None):
    """
    Load the portable JSON IsolationForest model and JSON scaler for a given workload.
    """
    wl_table = workloads_cfg if workloads_cfg is not None else WORKLOADS
    if workload_id not in wl_table:
        raise ValueError(f"Unknown workload_id {workload_id}. Must be 0-3.")

    workload = wl_table[workload_id]
    model_path = workload["model_path"]
    scaler_path = workload["scaler_path"]
    name = workload["name"]

    if not os.path.exists(model_path):
        raise FileNotFoundError(
            f"No trained model for workload '{name}' at '{model_path}'. "
            "Run training first."
        )
    if not os.path.exists(scaler_path):
        raise FileNotFoundError(
            f"No fitted scaler for workload '{name}' at '{scaler_path}'. "
            "Run training first."
        )

    scaler = load_scaler(scaler_path)
    entry = verify_forest_manifest_entry(model_path, workload_id, name)
    json_model_path = model_path if model_path.endswith(".json") else os.path.splitext(model_path)[0] + ".json"
    if not os.path.exists(json_model_path):
        raise FileNotFoundError(
            f"JSON IsolationForest model missing for workload '{name}' at '{json_model_path}'. "
            "Export iso_forest_*.json via i_forest_train."
        )
    model = JsonIsolationForest.from_json_file(json_model_path, manifest_entry=entry)
    return model, scaler, name


def load_available_models(workloads_cfg: dict | None = None) -> dict[int, dict]:
    """
    Pre-load all available workload models and log explicit degraded states
    for any missing or invalid workload baseline assets.

    When `workloads_cfg` is omitted, prefers valid runtime host-adapted baselines
    from `config.HOST_WORKLOADS` (`os_doctor/host_models/`) if present, falling
    back cleanly to shipped cold-start baselines in `WORKLOADS`.
    """
    use_default = workloads_cfg is None
    wl_table = workloads_cfg if workloads_cfg is not None else WORKLOADS
    host_table = getattr(config, "HOST_WORKLOADS", None) if use_default else None
    models: dict[int, dict] = {}
    for wid in sorted(wl_table):
        loaded_from_host = False
        if isinstance(host_table, dict) and wid in host_table:
            host_entry = host_table[wid]
            if os.path.exists(host_entry["model_path"]) and os.path.exists(host_entry["scaler_path"]):
                try:
                    model, scaler, name = _load_workload_assets(wid, workloads_cfg=host_table)
                    models[wid] = {"model": model, "scaler": scaler, "name": name}
                    print(f"[predict] Loaded host-adapted model for workload '{name}'")
                    loaded_from_host = True
                except (FileNotFoundError, ValueError) as exc:
                    msg = (
                        f"[predict] Host-adapted assets invalid for workload_id={wid} "
                        f"('{host_entry['name']}'); falling back to shipped baseline: {exc}"
                    )
                    logger.warning(msg)
                    print(msg)
        if loaded_from_host:
            continue
        try:
            model, scaler, name = _load_workload_assets(wid, workloads_cfg=wl_table)
            models[wid] = {"model": model, "scaler": scaler, "name": name}
            print(f"[predict] Loaded model for workload '{name}'")
        except (FileNotFoundError, ValueError) as exc:
            msg = (
                f"[predict] DEGRADED STATE: Baseline assets unavailable for "
                f"workload_id={wid} ('{wl_table[wid]['name']}'): {exc}"
            )
            logger.warning(msg)
            print(msg)
    return models


def _get_default_workload_id():
    """Fetch the latest deterministic workload and rule confidence, or fallback."""
    try:
        conn = sqlite3.connect(DB_PATH, timeout=2.0)
        cursor = conn.cursor()
        cursor.execute(
            "SELECT workload, state, workload_score "
            "FROM workload_events ORDER BY id DESC LIMIT 1"
        )
        row = cursor.fetchone()
        conn.close()
        if row:
            wl_str = (row[0] or "").lower()
            state = str(row[1] or "").upper()
            rule_score = float(row[2] or 0.0)
            wl_map = {
                "idle": 0, "browsing": 1, "coding": 2, "compilation": 2,
                "media_processing": 2, "gaming": 3, "video_call": 1,
            }
            if state in ("CONFIRMED", "OPTIMIZED"):
                conf = max(0.0, min(1.0, rule_score))
            elif state == "IDLE":
                conf = max(0.0, min(1.0, max(rule_score, 0.70)))
            else:
                conf = 0.0
            return wl_map.get(wl_str, 2), conf
    except Exception:
        pass
    return 2, 0.85


def _parse_workload_input(workload_input) -> tuple[int, float]:
    if isinstance(workload_input, (tuple, list)):
        wid = int(workload_input[0])
        conf = (
            float(workload_input[1])
            if len(workload_input) > 1 and workload_input[1] is not None
            else 0.85
        )
        return wid, conf
    if isinstance(workload_input, dict):
        wid = int(workload_input.get("workload_id", 2))
        conf = float(workload_input.get("confidence", 0.85))
        return wid, conf
    return int(workload_input), 0.85


def evaluate_anomaly_tick(
    raw_df: pd.DataFrame,
    metadata: dict,
    workload_id: int,
    focusos_confidence: float,
    models: dict[int, dict],
    calibrator: RollingIQRCalibrator,
    *,
    persist_alert: bool = True,
    alert_writer=write_to_alerts_table,
    guardrails: StatefulKernelGuardrails | None = None,
    models_lock=None,
    refitter: BackgroundHostRefitter | None = None,
) -> dict:
    """
    Score a single telemetry tick for `workload_id` using:
      1. Host-calibrated RobustScaler + workload-specific IsolationForest (never substituting another workload)
      2. Deterministic Linux kernel guardrails (stateless or stateful multi-tick)

    Writes standard {raw, scaled, workload_id, workload_name, focusos_confidence, anomaly_score}
    payloads to alerts.db whenever IsolationForest or kernel guardrails fire.
    """
    fast_raw = raw_df.attrs.get("_raw_row")
    if (
        fast_raw is not None
        and len(raw_df) == 1
        and tuple(raw_df.columns) == _ML_FEATURES_TUPLE
    ):
        raw_array = np.nan_to_num(fast_raw, nan=0.0)
    else:
        sub_df = raw_df if tuple(raw_df.columns) == _ML_FEATURES_TUPLE else raw_df[ML_FEATURES]
        if all(pd.api.types.is_numeric_dtype(dt) for dt in sub_df.dtypes):
            raw_array = np.nan_to_num(sub_df.to_numpy(dtype=np.float64, copy=True), nan=0.0)
        else:
            raw_array = sub_df.apply(pd.to_numeric, errors="coerce").fillna(0.0).to_numpy(dtype=np.float64)
    row0 = raw_array[0].tolist()
    raw_dict = {ML_FEATURES[i]: row0[i] for i in range(len(ML_FEATURES))}

    if guardrails is not None:
        guardrail_result = guardrails.evaluate(raw_dict)
    else:
        guardrail_result = evaluate_kernel_guardrails(raw_dict)
    guardrail_fired = guardrail_result["triggered"]

    if models_lock is not None:
        with models_lock:
            assets = models.get(workload_id)
    else:
        assets = models.get(workload_id)

    if assets is None:
        expected_name = WORKLOADS.get(workload_id, {}).get("name", f"unknown_{workload_id}")
        msg = (
            f"[predict] DEGRADED STATE: Workload '{expected_name}' (workload_id={workload_id}) "
            "assets are missing; skipping ML baseline scoring without fallback substitution."
        )
        logger.warning(msg)
        print(msg)

        if guardrail_fired:
            anomaly_score = guardrail_result["guardrail_score"]
            payload = {
                "raw": raw_dict,
                "scaled": dict(raw_dict),
                "workload_id": workload_id,
                "workload_name": expected_name,
                "focusos_confidence": focusos_confidence,
                "anomaly_score": anomaly_score,
                "guardrails": guardrail_result["violations"],
            }
            if persist_alert and alert_writer is not None:
                alert_writer(payload, metadata)
            return {
                "is_anomaly": True,
                "degraded": True,
                "workload_id": workload_id,
                "workload_name": expected_name,
                "anomaly_score": anomaly_score,
                "if_triggered": False,
                "guardrail_triggered": True,
                "violations": guardrail_result["violations"],
                "payload": payload,
            }

        return {
            "is_anomaly": False,
            "degraded": True,
            "workload_id": workload_id,
            "workload_name": expected_name,
            "anomaly_score": None,
            "if_triggered": False,
            "guardrail_triggered": False,
            "violations": [],
            "payload": None,
        }

    model = assets["model"]
    scaler = assets["scaler"]
    name = assets["name"]

    scaled_array = calibrator.transform(workload_id, raw_array, scaler)

    # IsolationForest.predict(X) internally calls decision_function(X) < 0.0;
    # evaluating decision_function once avoids traversing all 100 trees twice per tick.
    if_score = float(model.decision_function(scaled_array)[0])
    if_fired = bool(if_score < 0.0)

    is_anomaly = if_fired or guardrail_fired

    if is_anomaly:
        scaled_dict = {ML_FEATURES[i]: round(float(scaled_array[0, i]), 6) for i in range(len(ML_FEATURES))}
        effective_score = (
            round(min(if_score, guardrail_result["guardrail_score"]), 4)
            if guardrail_fired
            else round(if_score, 4)
        )
        trigger_source = (
            "IF+guardrail" if (if_fired and guardrail_fired)
            else ("guardrail" if guardrail_fired else "IsolationForest")
        )
        print(
            f"[{name}] ⚠ ANOMALY detected ({trigger_source})! "
            f"Score: {effective_score} (FocusOS conf: {focusos_confidence})"
        )

        payload = {
            "raw": raw_dict,
            "scaled": scaled_dict,
            "workload_id": workload_id,
            "workload_name": name,
            "focusos_confidence": focusos_confidence,
            "anomaly_score": effective_score,
        }
        if guardrail_fired:
            payload["guardrails"] = guardrail_result["violations"]

        if persist_alert and alert_writer is not None:
            alert_writer(payload, metadata)

        return {
            "is_anomaly": True,
            "degraded": False,
            "workload_id": workload_id,
            "workload_name": name,
            "anomaly_score": effective_score,
            "if_score": round(if_score, 4),
            "if_triggered": if_fired,
            "guardrail_triggered": guardrail_fired,
            "violations": guardrail_result["violations"],
            "payload": payload,
        }

    # Healthy tick: update per-workload rolling IQR window only on confirmed high-confidence ticks.
    try:
        conf_raw = float(focusos_confidence) if focusos_confidence is not None else 0.0
    except (TypeError, ValueError):
        conf_raw = 0.0
    conf_norm = (conf_raw / 100.0) if conf_raw > 1.0 else conf_raw
    if conf_norm >= 0.65:
        ts_val = metadata.get("timestamp") if isinstance(metadata, dict) else None
        recorded = calibrator.record_healthy_tick(
            workload_id,
            raw_array[0],
            timestamp=str(ts_val) if ts_val is not None else None,
        )
        if recorded and refitter is not None:
            refitter.maybe_schedule_refit(workload_id)
    rounded_score = round(if_score, 4)
    print(f"[{name}] Anomaly score: {rounded_score} (FocusOS conf: {focusos_confidence})")
    return {
        "is_anomaly": False,
        "degraded": False,
        "workload_id": workload_id,
        "workload_name": name,
        "anomaly_score": rounded_score,
        "if_score": rounded_score,
        "if_triggered": False,
        "guardrail_triggered": False,
        "violations": [],
        "payload": None,
    }


def _load_alerted_row_markers(alerts_db_path: str | None = None) -> tuple[set[int], set[str]]:
    """
    Seed already-alerted layer1_sys row IDs (and timestamps for legacy rows) from alerts.db
    so OS Doctor restarts never re-score previously alerted telemetry rows into duplicates.
    """
    target_path = alerts_db_path or alerts_db.ALERTS_DB_PATH
    scored_ids: set[int] = set()
    scored_timestamps: set[str] = set()
    if not target_path or not os.path.exists(target_path):
        return scored_ids, scored_timestamps

    conn = None
    try:
        conn = sqlite3.connect(target_path, timeout=2.0)
        tbl = conn.execute(
            "SELECT name FROM sqlite_master WHERE type='table' AND name=?",
            (ALERTS_TABLE_NAME,),
        ).fetchone()
        if not tbl:
            return scored_ids, scored_timestamps

        rows = conn.execute(f"SELECT metadata FROM {ALERTS_TABLE_NAME}").fetchall()
        for (meta_raw,) in rows:
            if not meta_raw:
                continue
            try:
                meta_obj = json.loads(meta_raw)
            except (TypeError, ValueError):
                continue
            if not isinstance(meta_obj, dict):
                continue
            sys_id = meta_obj.get("sys_id")
            if sys_id is not None:
                try:
                    scored_ids.add(int(sys_id))
                except (TypeError, ValueError):
                    pass
            ts_val = meta_obj.get("timestamp")
            if ts_val is not None:
                scored_timestamps.add(str(ts_val))
    except sqlite3.Error:
        pass
    finally:
        if conn is not None:
            conn.close()
    return scored_ids, scored_timestamps


def flag_anomaly(
    get_workload_id=None,
    *,
    payload_provider=None,
    stop_event=None,
    max_ticks: int | None = None,
    poll_interval: float = ANOMALY_CHECK_INTERVAL_SEC,
    db_path: str | None = None,
    workloads_cfg: dict | None = None,
    calibrator: RollingIQRCalibrator | None = None,
    alert_writer=write_to_alerts_table,
    scored_sys_ids: set[int] | None = None,
    os_doctor_db_path: str | None = None,
    enable_host_refit: bool | None = None,
    guardrails: StatefulKernelGuardrails | None = None,
):
    """
    Continuously predict anomalies using the workload-specific Linux baseline,
    rolling host IQR calibration (persisted across restarts in os_doctor.db),
    rate-limited background host refits with atomic model/scaler swaps,
    and stateful multi-tick deterministic kernel guardrails.

    ``payload_provider`` may be supplied by the live daemon to return
    ``(raw_df, scaled_df_or_none, metadata)`` from its in-memory telemetry
    ring.  When omitted, the existing SQLite-backed feature pipeline remains
    the fallback for offline callers, tests, and tools.
    """
    if get_workload_id is None:
        get_workload_id = _get_default_workload_id

    target_db_path = db_path or DB_PATH
    wl_table = workloads_cfg if workloads_cfg is not None else WORKLOADS
    models = load_available_models(workloads_cfg=workloads_cfg)

    if not models:
        msg = "[predict] DEGRADED STATE: No trained models found. Cannot start ML prediction."
        logger.error(msg)
        print(msg)
        return []

    if len(models) < len(wl_table):
        missing = [wl_table[w]["name"] for w in sorted(wl_table) if w not in models]
        msg = (
            f"[predict] DEGRADED STATE: Starting with {len(models)}/{len(wl_table)} "
            f"workload models loaded (missing: {', '.join(missing)})."
        )
        logger.warning(msg)
        print(msg)
    else:
        print(f"[predict] Anomaly detection started. {len(models)} workload model(s) loaded.")

    resolved_osd_db = os_doctor_db_path
    if resolved_osd_db is None and alert_writer is write_to_alerts_table:
        resolved_osd_db = getattr(config, "OS_DOCTOR_DB_PATH", None)

    if calibrator is not None:
        host_calibrator = calibrator
        if resolved_osd_db is None:
            resolved_osd_db = host_calibrator.db_path
    else:
        host_calibrator = RollingIQRCalibrator(db_path=resolved_osd_db)

    refit_wl_table = (
        workloads_cfg
        if workloads_cfg is not None
        else getattr(config, "HOST_WORKLOADS", wl_table)
    )
    models_lock = threading.RLock()
    should_enable_refit = (
        bool(enable_host_refit)
        if enable_host_refit is not None
        else bool(resolved_osd_db and alert_writer is write_to_alerts_table)
    )
    refitter = (
        BackgroundHostRefitter(
            os_doctor_db_path=resolved_osd_db,
            models=models,
            calibrator=host_calibrator,
            workloads_cfg=refit_wl_table,
            models_lock=models_lock,
        )
        if (should_enable_refit and resolved_osd_db)
        else None
    )
    stateful_guardrails = (
        guardrails
        if guardrails is not None
        else StatefulKernelGuardrails(
            persistence_ticks=int(getattr(config, "OS_DOCTOR_GUARDRAIL_PERSISTENCE_TICKS", 3)),
            dvfs_thermal_cooldown=int(getattr(config, "OS_DOCTOR_GUARDRAIL_DVFS_THERMAL_COOLDOWN", 3)),
        )
    )

    seen_sys_ids: set[int] = set(scored_sys_ids) if scored_sys_ids is not None else set()
    seen_timestamps: set[str] = set()
    if alert_writer is write_to_alerts_table:
        persisted_ids, persisted_ts = _load_alerted_row_markers()
        # Ring-buffer row IDs are daemon-session-local and restart from one;
        # only SQLite IDs are durable enough to compare across restarts.
        if payload_provider is None:
            seen_sys_ids.update(persisted_ids)
        seen_timestamps.update(persisted_ts)

    results = []
    ticks_run = 0

    try:
        while True:
            if stop_event is not None and stop_event.is_set():
                break

            in_warmup = False
            try:
                workload_id, focusos_confidence = _parse_workload_input(get_workload_id())
                if payload_provider is None:
                    raw_df, _, metadata = get_inference_payload_predict(target_db_path)
                else:
                    raw_df, _, metadata = payload_provider()

                if raw_df is None or metadata is None:
                    in_warmup = True
                else:
                    raw_sys_id = metadata.get("sys_id")
                    sys_id = None
                    if raw_sys_id is not None:
                        try:
                            sys_id = int(raw_sys_id)
                        except (TypeError, ValueError):
                            sys_id = None
                    sys_ts = str(metadata["timestamp"]) if metadata.get("timestamp") is not None else None

                    already_scored = (
                        (sys_id is not None and sys_id in seen_sys_ids)
                        or (sys_ts is not None and sys_ts in seen_timestamps)
                    )
                    if already_scored:
                        print(
                            f"[predict] Skipping already-scored layer1_sys row "
                            f"(sys_id={sys_id}, timestamp={sys_ts})."
                        )
                    else:
                        if sys_id is not None:
                            seen_sys_ids.add(sys_id)
                        if sys_ts is not None:
                            seen_timestamps.add(sys_ts)
                        if scored_sys_ids is not None and sys_id is not None:
                            scored_sys_ids.add(sys_id)

                        tick_res = evaluate_anomaly_tick(
                            raw_df=raw_df,
                            metadata=metadata,
                            workload_id=workload_id,
                            focusos_confidence=focusos_confidence,
                            models=models,
                            calibrator=host_calibrator,
                            persist_alert=True,
                            alert_writer=alert_writer,
                            guardrails=stateful_guardrails,
                            models_lock=models_lock,
                            refitter=refitter,
                        )
                        if max_ticks is not None:
                            results.append(tick_res)
            except Exception as exc:
                print(f"[predict] Error in flag_anomaly: {exc}")

            ticks_run += 1
            if max_ticks is not None and ticks_run >= max_ticks:
                break

            if poll_interval > 0:
                effective_wait = (
                    min(float(poll_interval), float(getattr(config, "ANOMALY_WARMUP_POLL_SEC", 10.0)))
                    if in_warmup
                    else float(poll_interval)
                )
                if stop_event is not None:
                    if stop_event.wait(timeout=effective_wait):
                        break
                else:
                    time.sleep(effective_wait)

    except KeyboardInterrupt:
        print("\n[predict] Anomaly detection stopped.")
    finally:
        if refitter is not None:
            refitter.wait_for_pending(timeout=10.0)

    return results
