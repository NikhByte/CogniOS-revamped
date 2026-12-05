"""
Isolated parity and schema validation suite for FocusOS:
  - `focusos/feature_engineer.py` (DataFrame, Rust/Python parity, and SQLite window status guards)
  - `focusos/models/classifier.py` (`preprocessor.json` manifest, `JsonStandardScaler` / `JsonLabelEncoder`
    1e-6 parity against scikit-learn, zero pickle/joblib/warning guarantees, and isolated DB inference)
  - `focusos/process_state.py` (no import-time DB touch and isolated `db_path` round-trip)
"""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
import hashlib
import json
import os
import random
import tempfile
import unittest
from unittest.mock import patch
import warnings

import joblib
import numpy as np
import pandas as pd
from sklearn.preprocessing import LabelEncoder, StandardScaler

import config
import db
from focusos.feature_engineer import (
    FEATURE_COLUMNS,
    extract_features,
    extract_features_from_db,
    extract_features_from_db_with_status,
    extract_features_py,
    truncate_contiguous_window,
)
from focusos.models.classifier import (
    EXPECTED_CLASSES,
    MODELS_DIR,
    PREPROCESSOR_FILENAME,
    PREPROCESSOR_SCHEMA_VERSION,
    JsonLabelEncoder,
    JsonStandardScaler,
    WorkloadPredictor,
    build_preprocessor_manifest,
    load_preprocessor_manifest,
    predict_live_workload,
    reset_predictor,
)
from focusos import process_state
from focusos.sliding_window import close_cached_read_connections


def _snapshot_live_db(path: str) -> tuple[bool, int | None, str | None]:
    abs_path = path if os.path.isabs(path) else os.path.join(config.BASE_DIR, path)
    if not os.path.exists(abs_path):
        return (False, None, None)
    digest = hashlib.sha256()
    with open(abs_path, "rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            digest.update(chunk)
    return (True, os.path.getsize(abs_path), digest.hexdigest())


def _build_telemetry_window(
    n_rows: int = 30,
    seed: int = 42,
    gap_at: int | None = None,
    gap_sec: float = 0.0,
) -> pd.DataFrame:
    rng = random.Random(seed)
    now_utc = datetime.now(timezone.utc)
    cur_ts = now_utc - timedelta(seconds=n_rows * 2 + int(gap_sec))
    sent = 2_000_000.0
    recv = 4_000_000.0
    ctx = 80_000.0
    user_t = 320.0
    sys_t = 55.0
    rows = []
    for i in range(n_rows):
        if i > 0:
            step = gap_sec if (gap_at is not None and i == gap_at) else 2.0
            cur_ts = cur_ts + timedelta(seconds=step)
            sent += rng.uniform(25_000.0, 400_000.0)
            recv += rng.uniform(50_000.0, 800_000.0)
            ctx += rng.uniform(900.0, 15_000.0)
            user_t += rng.uniform(0.4, 5.0)
            sys_t += rng.uniform(0.1, 1.2)
        procs = json.dumps([
            ["rustc" if i % 2 == 0 else "code", round(rng.uniform(8.0, 72.0), 2), 5.0],
            ["firefox", round(rng.uniform(1.5, 18.0), 2), 7.4],
        ])
        rows.append({
            "timestamp": cur_ts.isoformat(),
            "cpu_usage_percent": rng.uniform(6.0, 90.0),
            "memory_percent": 44.0 + i * 0.12 + rng.uniform(-0.3, 0.3),
            "swap_percent": rng.uniform(0.0, 8.0),
            "net_bytes_sent": sent,
            "net_bytes_recv": recv,
            "net_rate_mb_s": rng.uniform(0.05, 12.0),
            "udp_tcp_ratio": rng.uniform(0.02, 1.8),
            "disk_read_mb_s": rng.uniform(0.0, 38.0),
            "disk_write_mb_s": rng.uniform(0.0, 28.0),
            "total_processes": float(rng.randint(250, 580)),
            "num_threads": float(rng.randint(800, 2200)),
            "load_avg_1": rng.uniform(0.3, 10.0),
            "cpu_ctx_switches": ctx,
            "cpu_user_time": user_t,
            "cpu_system_time": sys_t,
            "cpu_psi_some_avg10": rng.uniform(0.0, 28.0),
            "memory_psi_some_avg10": rng.uniform(0.0, 6.0),
            "memory_psi_full_avg10": rng.uniform(0.0, 2.5),
            "io_psi_some_avg10": rng.uniform(0.0, 15.0),
            "process_data": procs,
        })
    return pd.DataFrame(rows)


def _insert_window_into_db(db_path: str, win_df: pd.DataFrame) -> None:
    conn = db.create_connection(db_path)
    try:
        for row in win_df.to_dict(orient="records"):
            conn.execute(
                """
                INSERT INTO layer1_sys (
                    timestamp, cpu_usage_percent, memory_percent, swap_percent,
                    net_bytes_sent, net_bytes_recv, net_rate_mb_s, udp_tcp_ratio,
                    disk_read_mb_s, disk_write_mb_s, total_processes, num_threads,
                    load_avg_1, cpu_ctx_switches, cpu_user_time, cpu_system_time,
                    cpu_psi_some_avg10, memory_psi_some_avg10, memory_psi_full_avg10,
                    io_psi_some_avg10, process_data
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    row["timestamp"], row["cpu_usage_percent"], row["memory_percent"],
                    row["swap_percent"], row["net_bytes_sent"], row["net_bytes_recv"],
                    row["net_rate_mb_s"], row["udp_tcp_ratio"], row["disk_read_mb_s"],
                    row["disk_write_mb_s"], row["total_processes"], row["num_threads"],
                    row["load_avg_1"], row["cpu_ctx_switches"], row["cpu_user_time"],
                    row["cpu_system_time"], row["cpu_psi_some_avg10"],
                    row["memory_psi_some_avg10"], row["memory_psi_full_avg10"],
                    row["io_psi_some_avg10"], row["process_data"],
                ),
            )
        conn.commit()
    finally:
        conn.close()


class TestFocusOSParity(unittest.TestCase):
    """Isolated 1e-6 numerical parity and schema tests for FocusOS feature engineering and classification."""

    def setUp(self):
        self._live_snapshots = {
            "telemetry": _snapshot_live_db(config.DB_PATH),
            "alerts": _snapshot_live_db(config.ALERTS_DB_PATH),
            "blackbox": _snapshot_live_db(config.BLACKBOX_DB_PATH),
        }

    def tearDown(self):
        close_cached_read_connections()
        after = {
            "telemetry": _snapshot_live_db(config.DB_PATH),
            "alerts": _snapshot_live_db(config.ALERTS_DB_PATH),
            "blackbox": _snapshot_live_db(config.BLACKBOX_DB_PATH),
        }
        self.assertEqual(self._live_snapshots, after, "Live SQLite DBs were modified during test!")

    def test_01_feature_engineer_dataframe_and_sqlite_parity_1e6(self):
        """extract_features, extract_features_py, and extract_features_from_db agree within 1e-6."""
        for seed in (11, 29, 73):
            win_df = _build_telemetry_window(n_rows=30, seed=seed)
            for cores in (4, 8, 16):
                feat_fast = extract_features(win_df, cpu_cores=cores)
                feat_py = extract_features_py(win_df, cpu_cores=cores)
                self.assertEqual(list(feat_fast.columns), FEATURE_COLUMNS)
                self.assertEqual(list(feat_py.columns), FEATURE_COLUMNS)
                np.testing.assert_allclose(
                    feat_fast.to_numpy(dtype=np.float64),
                    feat_py.to_numpy(dtype=np.float64),
                    atol=1e-6,
                    rtol=0.0,
                )

        # Isolated SQLite window extraction + session gap/staleness status parity
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp_db = os.path.join(tmpdir, "focusos_feats.db")
            win_df = _build_telemetry_window(n_rows=30, seed=101)
            _insert_window_into_db(tmp_db, win_df)

            latest_ts = win_df["timestamp"].iloc[-1]
            db_feats, db_count = extract_features_from_db(
                db_path=tmp_db, limit=30, cpu_cores=8, now=latest_ts
            )
            df_feats = extract_features(win_df, cpu_cores=8)
            self.assertEqual(db_count, 30)
            np.testing.assert_allclose(
                db_feats.to_numpy(dtype=np.float64),
                df_feats.to_numpy(dtype=np.float64),
                atol=1e-6,
                rtol=0.0,
            )

            # Stale window guard
            future_now = (datetime.fromisoformat(latest_ts) + timedelta(seconds=120)).isoformat()
            stale_df, count, status = extract_features_from_db_with_status(
                db_path=tmp_db, now=future_now, max_stale_sec=15.0
            )
            self.assertIsNone(stale_df)
            self.assertEqual(status, "stale_window")

            # Gap truncation guard: 45s gap at row 20 keeps only the contiguous 10-row suffix
            gapped_db = os.path.join(tmpdir, "focusos_gapped.db")
            gapped_df = _build_telemetry_window(n_rows=30, seed=202, gap_at=20, gap_sec=45.0)
            _insert_window_into_db(gapped_db, gapped_df)
            truncated = truncate_contiguous_window(gapped_df)
            self.assertEqual(len(truncated), 10)

            gap_feats, sample_count, gap_status = extract_features_from_db_with_status(
                db_path=gapped_db,
                limit=30,
                cpu_cores=8,
                now=gapped_df["timestamp"].iloc[-1],
            )
            self.assertEqual(gap_status, "ok")
            self.assertEqual(sample_count, 10)
            np.testing.assert_allclose(
                gap_feats.to_numpy(dtype=np.float64),
                extract_features(truncated, cpu_cores=8).to_numpy(dtype=np.float64),
                atol=1e-6,
                rtol=0.0,
            )

    def test_02_preprocessor_json_schema_and_sklearn_parity_1e6(self):
        """preprocessor.json matches StandardScaler + LabelEncoder within 1e-6 and duplicate models_saved is gone."""
        preprocessor_path = os.path.join(MODELS_DIR, PREPROCESSOR_FILENAME)
        model_path = os.path.join(MODELS_DIR, "xgboost_model.json")
        self.assertTrue(os.path.isfile(preprocessor_path))
        self.assertTrue(os.path.isfile(model_path))

        # Duplicate focusos/models_saved/ directory and legacy split/pkl files must not exist
        duplicate_dir = os.path.join(os.path.dirname(os.path.dirname(MODELS_DIR)), "models_saved")
        self.assertFalse(os.path.exists(duplicate_dir))
        for forbidden in ("scaler.pkl", "label_encoder.pkl", "feature_columns.pkl", "scaler.json", "label_encoder.json", "feature_columns.json"):
            self.assertFalse(os.path.exists(os.path.join(MODELS_DIR, forbidden)), f"Stale artifact remains: {forbidden}")

        with open(preprocessor_path, "r", encoding="utf-8") as fh:
            manifest = json.load(fh)
        self.assertEqual(manifest["schema_version"], PREPROCESSOR_SCHEMA_VERSION)
        self.assertEqual(manifest["feature_columns"], FEATURE_COLUMNS)
        self.assertEqual(set(manifest["label_encoder"]["classes"]), EXPECTED_CLASSES)

        # Direct 1e-6 parity between sklearn StandardScaler/LabelEncoder and JsonStandardScaler/JsonLabelEncoder
        rng = np.random.default_rng(77)
        X_train = rng.normal(loc=25.0, scale=12.0, size=(140, len(FEATURE_COLUMNS)))
        X_train[:, -1] = 3.0  # zero-variance column edge case
        X_eval = rng.normal(loc=25.0, scale=12.0, size=(35, len(FEATURE_COLUMNS)))
        labels = [sorted(EXPECTED_CLASSES)[i % len(EXPECTED_CLASSES)] for i in range(140)]

        sk_scaler = StandardScaler().fit(X_train)
        sk_le = LabelEncoder().fit(labels)

        with tempfile.TemporaryDirectory() as tmpdir:
            tmp_manifest = os.path.join(tmpdir, PREPROCESSOR_FILENAME)
            payload = build_preprocessor_manifest(
                JsonStandardScaler.from_sklearn(sk_scaler, FEATURE_COLUMNS),
                JsonLabelEncoder([str(c) for c in sk_le.classes_]),
                FEATURE_COLUMNS,
            )
            with open(tmp_manifest, "w", encoding="utf-8") as fh:
                json.dump(payload, fh)

            loaded_scaler, loaded_le, loaded_cols = load_preprocessor_manifest(tmp_manifest)
            self.assertEqual(loaded_cols, FEATURE_COLUMNS)
            np.testing.assert_allclose(
                loaded_scaler.transform(X_eval),
                sk_scaler.transform(X_eval),
                atol=1e-6,
                rtol=0.0,
            )
            np.testing.assert_array_equal(loaded_le.transform(labels), sk_le.transform(labels))
            np.testing.assert_array_equal(
                loaded_le.inverse_transform(sk_le.transform(labels)),
                sk_le.inverse_transform(sk_le.transform(labels)),
            )

            # Corrupt schema_version rejected deterministically
            payload["schema_version"] = 999
            with open(tmp_manifest, "w", encoding="utf-8") as fh:
                json.dump(payload, fh)
            with self.assertRaisesRegex(ValueError, "schema_version"):
                load_preprocessor_manifest(tmp_manifest)

    def test_03_classifier_inference_zero_warnings_no_joblib_and_isolated_process_state(self):
        """WorkloadPredictor and predict_live_workload run with zero warnings, zero joblib calls, and isolated DBs."""
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp_db = os.path.join(tmpdir, "live_infer.db")
            win_df = _build_telemetry_window(n_rows=30, seed=303)
            _insert_window_into_db(tmp_db, win_df)

            with warnings.catch_warnings(record=True) as caught, \
                 patch.object(joblib, "load", side_effect=AssertionError("joblib.load forbidden in FocusOS")):
                warnings.simplefilter("always")
                reset_predictor()
                predictor = WorkloadPredictor()
                feats_df = extract_features(win_df)
                direct_pred = predictor.predict(feats_df)
                live_pred = predict_live_workload(
                    db_path=tmp_db,
                    now=win_df["timestamp"].iloc[-1],
                )

            self.assertEqual(caught, [], f"Unexpected warnings in FocusOS inference: {caught}")
            self.assertTrue(live_pred["is_valid"])
            self.assertEqual(live_pred["status"], "ok")
            self.assertEqual(live_pred["workload"], direct_pred["workload"])
            self.assertAlmostEqual(live_pred["confidence_pct"], direct_pred["confidence"], delta=1e-6)
            for cls_name in EXPECTED_CLASSES:
                self.assertAlmostEqual(
                    live_pred["probabilities_pct"][cls_name],
                    direct_pred["probabilities"][cls_name],
                    delta=1e-6,
                )

            # Verify process_state operates exclusively against isolated db_path
            ps_db = os.path.join(tmpdir, "proc_state.db")
            process_state._registry.clear()
            process_state._loaded_db_path = None
            self.assertFalse(process_state.is_tracked(999991, db_path=ps_db))
            self.assertFalse(os.path.exists(ps_db), "Read-only check must not create DB file")


if __name__ == "__main__":
    unittest.main()
