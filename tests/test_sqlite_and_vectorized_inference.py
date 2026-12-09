"""
End-to-end verification tests for SQLite telemetry indexing, throttled retention
pruning, FocusOS & OS Doctor vectorized inference parity, daemon t4 shutdown,
and sub-5ms combined inference latency.
"""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
import inspect
import io
import json
import os
import re
import sqlite3
import tempfile
import threading
import time
import unittest
from unittest.mock import patch
import contextlib

import numpy as np
import pandas as pd

import cognios_as_daemon
import config
from config import (
    ANOMALY_CHECK_INTERVAL_SEC,
    TELEMETRY_PRUNE_INTERVAL_SEC,
    TELEMETRY_RETENTION_SEC,
    WORKLOADS,
)
import db
from focusos import feature_engineer
from focusos.feature_engineer import FEATURE_COLUMNS, extract_features, extract_features_py
from focusos.kernel import force_python_fallback
from focusos.models import classifier
from focusos.models.classifier import WorkloadPredictor, predict_live_workload
from focusos.rules import process_vocab
from focusos.sliding_window import (
    close_cached_read_connections,
    get_cached_read_connection,
    get_window_from_db,
)
from os_doctor import alerts_db, featuring, i_forest_predict, llm_layer
from os_doctor.featuring import (
    ML_FEATURES,
    _has_bounded_offset_row,
    build_unified_vector,
    close_cached_os_doctor_connections,
    extract_and_engineer_processes,
    extract_and_engineer_sys,
    get_cached_os_doctor_connection,
    get_inference_payload_predict,
    get_inference_payload_train,
)
from os_doctor.os_doctor_db import generate_linux_workload_dataframe
import overhead
from utils.helpers import format_utc_iso


def _insert_sample_layer1(conn: sqlite3.Connection, ts_iso: str, seq: int = 0) -> None:
    proc_json = json.dumps([["code", 18.0, 5.0], ["firefox", 8.5, 7.2], ["clang++", 35.0, 4.1]])
    db.write_layer1(
        conn,
        ts_iso,
        25.0 + (seq % 10),
        3000.0 + (seq % 4) * 25.0,
        150.0 + seq * 0.5,
        30.0 + seq * 0.1,
        500.0 + seq * 0.4,
        0.5,
        180.0 + seq * 0.6,
        10000.0 + seq * 350.0,
        45.0 + (seq % 5) * 0.2,
        8 * 1024**3,
        8 * 1024**3,
        2 * 1024**3,
        512 * 1024**2,
        1.5,
        0,
        0,
        50.0,
        1.5,
        2.0,
        100 + seq,
        120 + seq,
        1.2,
        1.0,
        0.9,
        310,
        3,
        307,
        0,
        50.0,
        55.0,
        95.0,
        0.4,
        1048576 + seq * 131072,
        2097152 + seq * 262144,
        100 + seq * 8,
        150 + seq * 10,
        0,
        0,
        proc_json,
        920 + (seq % 4),
        nr_running_per_core=0.35,
        involuntary_context_switch_rate=280.0,
        uninterruptible_d_state_count=0,
        cpu_iowait_percent=0.5,
        cpu_psi_some_avg10=2.0,
        memory_psi_some_avg10=0.3,
        memory_psi_full_avg10=0.0,
        io_psi_some_avg10=1.0,
        io_psi_full_avg10=0.0,
        direct_reclaim_rate=0.0,
        major_page_fault_rate=0.1,
        swap_out_rate=0.0,
        io_latency=1.1,
        system_open_fds=1500 + (seq % 5),
        thermal_throttling_events=0.0,
        tcp_retrans_rate=0.02,
        udp_tcp_ratio=0.11,
    )


class TestSQLiteIndexingAndRetention(unittest.TestCase):
    """Requirements 1, 2, 3, 4 & Acceptance Criteria 1: Indexes, EXPLAIN QUERY PLAN, and pruning."""

    def tearDown(self):
        close_cached_read_connections()
        close_cached_os_doctor_connections()

    def test_01_idx_layer1_sys_timestamp_new_and_legacy_databases(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            # 1. Fresh DB via create_connection
            fresh_db = os.path.join(tmpdir, "fresh.db")
            conn = db.create_connection(fresh_db)
            indexes = {
                row[1]
                for row in conn.execute("PRAGMA index_list('layer1_sys')").fetchall()
            }
            conn.close()
            self.assertIn("idx_layer1_sys_timestamp", indexes)

            # 2. Legacy DB missing idx_layer1_sys_timestamp backfilled by ensure_wal_mode
            legacy_db = os.path.join(tmpdir, "legacy.db")
            raw = sqlite3.connect(legacy_db)
            raw.execute(
                "CREATE TABLE layer1_sys (id INTEGER PRIMARY KEY AUTOINCREMENT, timestamp TEXT NOT NULL, cpu_usage_percent REAL)"
            )
            raw.commit()
            raw.close()

            db.ensure_wal_mode(legacy_db)
            chk = sqlite3.connect(legacy_db)
            legacy_indexes = {
                row[1]
                for row in chk.execute("PRAGMA index_list('layer1_sys')").fetchall()
            }
            chk.close()
            self.assertIn("idx_layer1_sys_timestamp", legacy_indexes)

    def test_02_explain_query_plan_zero_temp_btrees(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            db_path = os.path.join(tmpdir, "eqp.db")
            conn = db.create_connection(db_path)
            db.init_layer2_db(conn)

            pk_queries = [
                ("SELECT * FROM layer1_sys ORDER BY id DESC LIMIT ?", (30,)),
                ("SELECT 1 FROM layer1_sys ORDER BY id DESC LIMIT 1 OFFSET ?", (119,)),
                ("SELECT id, timestamp, cpu_freq FROM layer1_sys ORDER BY id DESC LIMIT ?", (168,)),
            ]
            for sql, params in pk_queries:
                plan_rows = conn.execute(f"EXPLAIN QUERY PLAN {sql}", params).fetchall()
                plan_text = " | ".join(str(r[-1]) for r in plan_rows).upper()
                self.assertNotIn(
                    "TEMP B-TREE",
                    plan_text,
                    f"Unexpected TEMP B-TREE sort in plan for `{sql}`: {plan_text}",
                )
                # In SQLite, `id INTEGER PRIMARY KEY AUTOINCREMENT` IS the rowid B-tree,
                # so reverse primary-key traversal reports `SCAN LAYER1_SYS` with zero temp B-tree.
                self.assertIn("SCAN LAYER1_SYS", plan_text)

            ts_queries = [
                ("SELECT * FROM layer1_sys ORDER BY timestamp DESC LIMIT ?", (30,)),
                (
                    "DELETE FROM layer1_sys WHERE timestamp >= '1970-01-01' AND timestamp < ?",
                    ("2026-01-01T00:00:00+00:00",),
                ),
            ]
            for sql, params in ts_queries:
                plan_rows = conn.execute(f"EXPLAIN QUERY PLAN {sql}", params).fetchall()
                plan_text = " | ".join(str(r[-1]) for r in plan_rows).upper()
                self.assertNotIn(
                    "TEMP B-TREE",
                    plan_text,
                    f"Unexpected TEMP B-TREE sort in plan for `{sql}`: {plan_text}",
                )
                self.assertIn(
                    "IDX_LAYER1_SYS_TIMESTAMP",
                    plan_text,
                    f"Expected idx_layer1_sys_timestamp index scan for `{sql}`, got: {plan_text}",
                )
            conn.close()

    def test_03_throttled_retention_pruning_layer1_and_layer2(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            db_path = os.path.join(tmpdir, "prune.db")
            conn = db.create_connection(db_path)
            db.init_layer2_db(conn)

            now_dt = datetime.now(timezone.utc)
            expired_iso = format_utc_iso(
                now_dt - timedelta(seconds=TELEMETRY_RETENTION_SEC + 3600)
            )
            recent_iso = format_utc_iso(now_dt - timedelta(seconds=30))
            now_iso = format_utc_iso(now_dt)

            # Seed an expired row directly, then trigger write_layer1 (first prune runs immediately)
            conn.execute(
                "INSERT INTO layer1_sys (timestamp, cpu_usage_percent) VALUES (?, ?)",
                (expired_iso, 12.0),
            )
            conn.execute(
                "INSERT INTO layer1_sys (timestamp, cpu_usage_percent) VALUES (?, ?)",
                (recent_iso, 18.0),
            )
            conn.commit()
            db._last_layer1_prune_times.pop(id(conn), None)
            _insert_sample_layer1(conn, now_iso, seq=1)

            remaining_ts = [
                r[0] for r in conn.execute("SELECT timestamp FROM layer1_sys ORDER BY id ASC").fetchall()
            ]
            self.assertNotIn(expired_iso, remaining_ts)
            self.assertIn(recent_iso, remaining_ts)
            self.assertIn(now_iso, remaining_ts)

            # Insert another expired row immediately: throttle prevents prune within TELEMETRY_PRUNE_INTERVAL_SEC
            expired_iso_2 = format_utc_iso(
                now_dt - timedelta(seconds=TELEMETRY_RETENTION_SEC + 7200)
            )
            conn.execute(
                "INSERT INTO layer1_sys (timestamp, cpu_usage_percent) VALUES (?, ?)",
                (expired_iso_2, 11.0),
            )
            conn.commit()
            _insert_sample_layer1(conn, format_utc_iso(now_dt + timedelta(seconds=1)), seq=2)
            throttled_ts = [
                r[0] for r in conn.execute("SELECT timestamp FROM layer1_sys").fetchall()
            ]
            self.assertIn(expired_iso_2, throttled_ts)

            # Advance past TELEMETRY_PRUNE_INTERVAL_SEC -> expired_iso_2 is pruned
            db.prune_layer1_records(
                conn, now=time.time() + TELEMETRY_PRUNE_INTERVAL_SEC + 5.0
            )
            post_prune_ts = [
                r[0] for r in conn.execute("SELECT timestamp FROM layer1_sys").fetchall()
            ]
            self.assertNotIn(expired_iso_2, post_prune_ts)

            # Layer 2 retention pruning + throttling
            now_ep = time.time()
            expired_ep = now_ep - (TELEMETRY_RETENTION_SEC + 3600)
            conn.execute(
                f"INSERT INTO layer2_proc VALUES (NULL, ?, {', '.join('NULL' for _ in range(55))})",
                (expired_ep,),
            )
            conn.commit()
            db._last_layer2_prune_times.pop(id(conn), None)
            db.write_layer2(
                conn,
                [{"pid": 101, "ppid": 1, "name": "code", "status": "running", "cpu_peak": 12.5}],
                [{"pid": 101, "ppid": 1, "name": "code", "status": "running", "ram_peak": 400.0, "open_fds": 50.0}],
            )
            l2_ts = [r[0] for r in conn.execute("SELECT timestamp FROM layer2_proc").fetchall()]
            self.assertEqual(len(l2_ts), 1)
            self.assertGreater(l2_ts[0], now_ep - 10.0)
            conn.close()

    def test_04_sliding_window_thread_local_reuse_and_sub_1ms_on_604800_rows(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            db_path = os.path.join(tmpdir, "week_604800.db")
            overhead._populate_benchmark_sqlite_db(db_path, total_sys_rows=604_800, n_proc_rows=30)

            c1 = get_cached_read_connection(db_path)
            c2 = get_cached_read_connection(db_path)
            self.assertIs(c1, c2)

            worker_conns = []
            t = threading.Thread(target=lambda: worker_conns.append(get_cached_read_connection(db_path)))
            t.start()
            t.join()
            self.assertEqual(len(worker_conns), 1)
            self.assertIsNot(c1, worker_conns[0])

            # Warm up once, then measure 80 window reads on 604,800 rows
            warm = get_window_from_db(db_path=db_path, limit=30)
            self.assertIsNotNone(warm)
            self.assertEqual(len(warm), 30)

            iters = 80
            t0 = time.perf_counter()
            for _ in range(iters):
                win = get_window_from_db(db_path=db_path, limit=30)
            mean_win_ms = ((time.perf_counter() - t0) * 1000.0) / iters
            self.assertEqual(len(win), 30)
            self.assertLess(
                mean_win_ms,
                1.0,
                f"Expected < 1.0 ms window query on 604,800 rows, got {mean_win_ms:.3f} ms",
            )

            # Also verify OS Doctor payload extraction < 2.0 ms on the same 604,800-row DB
            get_inference_payload_predict(db_path)
            t1 = time.perf_counter()
            for _ in range(iters):
                raw_df, _, meta = get_inference_payload_predict(db_path)
            mean_payload_ms = ((time.perf_counter() - t1) * 1000.0) / iters
            self.assertIsNotNone(raw_df)
            self.assertIsNotNone(meta)
            self.assertLess(
                mean_payload_ms,
                2.0,
                f"Expected < 2.0 ms OS Doctor payload extraction on 604,800 rows, got {mean_payload_ms:.3f} ms",
            )


class TestOSDoctorFeaturingAndParity(unittest.TestCase):
    """Requirements 4, 5 & Guardrails 1, 3, 5: Connection reuse, no unused diffs, parity, alert schemas."""

    def tearDown(self):
        close_cached_os_doctor_connections()

    def test_05_os_doctor_connection_reuse_bounded_offset_and_no_proc_gradients(self):
        src = inspect.getsource(featuring)
        self.assertNotIn("SELECT COUNT(*)", src.upper())
        self.assertNotIn("fromisoformat", src)

        with tempfile.TemporaryDirectory() as tmpdir:
            db_path = os.path.join(tmpdir, "osd_feat.db")
            overhead._populate_benchmark_sqlite_db(db_path, total_sys_rows=150, n_proc_rows=28)

            conn1 = get_cached_os_doctor_connection(db_path)
            conn2 = get_cached_os_doctor_connection(db_path)
            self.assertIs(conn1, conn2)

            cur = conn1.cursor()
            self.assertTrue(_has_bounded_offset_row(cur, "layer1_sys", 120))
            self.assertFalse(_has_bounded_offset_row(cur, "layer1_sys", 500))

            proc_vec = extract_and_engineer_processes(db_path, conn=conn1)
            self.assertEqual(len(proc_vec), 1)
            self.assertEqual(len(proc_vec.columns), 55)
            gradient_cols = [c for c in proc_vec.columns if c.endswith("_gradient")]
            self.assertEqual(gradient_cols, [])

            # Verify exact parity between get_inference_payload_predict and step-by-step unified vector
            sys_vec = extract_and_engineer_sys(db_path, conn=conn1)
            expected_df, expected_meta = build_unified_vector(sys_vec, proc_vec)
            actual_df, scaled_df, actual_meta = get_inference_payload_predict(db_path)
            self.assertIsNone(scaled_df)
            self.assertEqual(list(actual_df.columns), ML_FEATURES)
            np.testing.assert_allclose(
                actual_df.to_numpy(dtype=np.float64),
                expected_df.to_numpy(dtype=np.float64),
                atol=1e-6,
                rtol=0.0,
            )
            self.assertEqual(actual_meta, expected_meta)
            self.assertIn("cpu_1_name", actual_meta)
            self.assertIn("ram_1_open_fds", actual_meta)

            # Also verify coerce_nulls=False parity on NULL /proc columns via get_inference_payload_train
            conn_w = db.create_connection(db_path)
            now_dt = datetime.now(timezone.utc)
            conn_w.execute(
                "UPDATE layer1_sys SET cpu_psi_some_avg10 = NULL, tcp_retrans_rate = NULL"
            )
            conn_w.commit()
            conn_w.close()
            train_df, _ = get_inference_payload_train(db_path, coerce_nulls=False, now=now_dt)
            self.assertIsNotNone(train_df)
            self.assertTrue(np.isnan(train_df["cpu_psi_some_avg10"].iloc[0]))
            self.assertTrue(np.isnan(train_df["tcp_retrans_rate"].iloc[0]))

    def test_06_isolation_forest_vectorized_scoring_parity_and_single_pass_guardrail(self):
        eval_src = inspect.getsource(i_forest_predict.evaluate_anomaly_tick)
        self.assertIn("model.decision_function(scaled_array)", eval_src)
        self.assertNotIn("model.predict(", eval_src)

        loaded_models = i_forest_predict.load_available_models()
        for wid, cfg in WORKLOADS.items():
            with force_python_fallback():
                py_ref_model = i_forest_predict.JsonIsolationForest.from_json_file(cfg["model_path"])
            scaler = loaded_models[wid]["scaler"]
            fast_model = loaded_models[wid]["model"]

            df, _ = generate_linux_workload_dataframe(wid, n_rows=256, seed=300 + wid)
            X_scaled = scaler.transform(df[ML_FEATURES].to_numpy(dtype=np.float64))

            ref_scores = np.array([float(py_ref_model.decision_function(X_scaled[i : i + 1])[0]) for i in range(64)])
            fast_scores = np.array([float(fast_model.decision_function(X_scaled[i : i + 1])[0]) for i in range(64)])

            self.assertTrue(np.allclose(fast_scores, ref_scores, atol=1e-6, rtol=0.0))
            np.testing.assert_array_equal(fast_scores < 0.0, ref_scores < 0.0)

        from os_doctor.i_forest_train import fit_and_export_from_dataframe

        with tempfile.TemporaryDirectory() as tmpdir:
            tmp_m = os.path.join(tmpdir, "iso_forest_idle.json")
            tmp_s = os.path.join(tmpdir, "scaler_idle.json")
            df_idle, _ = generate_linux_workload_dataframe(0, n_rows=256, seed=901)
            raw_sk, fitted_scaler = fit_and_export_from_dataframe(0, df_idle, model_path=tmp_m, scaler_path=tmp_s)
            json_models = i_forest_predict.load_available_models(
                workloads_cfg={0: {"name": "idle", "table": "os_doctor_train_i", "model_path": tmp_m, "scaler_path": tmp_s}}
            )
            X_s = fitted_scaler.transform(df_idle[ML_FEATURES].to_numpy(dtype=np.float64))
            sk_scores = raw_sk.decision_function(X_s[:64])
            rust_scores = np.array([float(json_models[0]["model"].decision_function(X_s[i : i + 1])[0]) for i in range(64)])
            self.assertTrue(np.allclose(rust_scores, sk_scores, atol=1e-6, rtol=0.0))
            np.testing.assert_array_equal(rust_scores < 0.0, sk_scores < 0.0)


class TestFocusOSVectorizationAndParity(unittest.TestCase):
    """Requirements 6, 7, 8, 9 & Acceptance Criteria 2: Feature extraction, regexes, Booster.inplace_predict."""

    def test_07_feature_engineer_single_pass_json_fromisoformat_and_parity(self):
        fe_src = inspect.getsource(feature_engineer)
        self.assertNotIn("pd.to_datetime", fe_src)
        self.assertIn("fromisoformat", fe_src)

        base = datetime(2026, 6, 1, 12, 0, 0, tzinfo=timezone.utc)
        rows = []
        for i in range(30):
            procs = [
                ["code", 14.0, 5.0],
                ["google-chrome", 9.0, 6.5],
                ["rustc", 55.0, 4.0] if i == 20 else ["bash", 0.5, 0.2],
            ]
            rows.append({
                "timestamp": (base + timedelta(seconds=i * 1.5)).isoformat(),
                "cpu_usage_percent": 32.0 + (i % 7) * 2.5,
                "memory_percent": 48.0 + i * 0.05,
                "swap_percent": 1.2,
                "net_bytes_sent": 1_000_000 + i * 65_536,
                "net_bytes_recv": 2_000_000 + i * 131_072,
                "net_rate_mb_s": 0.25 + (i % 3) * 0.04,
                "udp_tcp_ratio": 0.14,
                "disk_read_mb_s": 1.1,
                "disk_write_mb_s": 2.3,
                "total_processes": 340,
                "num_threads": 960,
                "load_avg_1": 2.4,
                "cpu_ctx_switches": 50_000 + i * 640,
                "cpu_user_time": 400.0 + i * 0.8,
                "cpu_system_time": 80.0 + i * 0.2,
                "cpu_psi_some_avg10": 1.8,
                "memory_psi_some_avg10": 0.4,
                "io_psi_some_avg10": 0.9,
                "process_data": json.dumps(procs),
            })
        df = pd.DataFrame(rows)

        # Verify json.loads is called at most once per unique row string (2 unique JSON payloads across 30 rows)
        with patch.object(feature_engineer.json, "loads", wraps=json.loads) as spy_loads:
            feats_py = extract_features_py(df, cpu_cores=8)
            self.assertLessEqual(spy_loads.call_count, 2)

        feats_main = extract_features(df, cpu_cores=8)
        self.assertEqual(list(feats_main.columns), FEATURE_COLUMNS)
        np.testing.assert_allclose(
            feats_main.to_numpy(dtype=np.float64),
            feats_py.to_numpy(dtype=np.float64),
            atol=1e-6,
            rtol=0.0,
        )
        self.assertEqual(float(feats_main["vscode_active"].iloc[0]), 1.0)
        self.assertEqual(float(feats_main["browser_active"].iloc[0]), 1.0)
        self.assertEqual(float(feats_main["compiler_active"].iloc[0]), 1.0)

    def test_08_process_vocab_precompiled_regex_parity(self):
        self.assertEqual(len(process_vocab._COMPILED_BUCKET_PATTERNS), len(process_vocab.WORKLOAD_BUCKETS))
        self.assertIsInstance(process_vocab._COMPILED_PROTECTED_PATTERN, re.Pattern)

        test_names = [
            "gcc", "/usr/bin/clang++", "code-insiders", "google-chrome-stable",
            "zoom", "steam", "ffmpeg", "systemd", "kworker/u16:2", "pipewire",
            "unknown_service", "my_code_helper_99", "",
        ]
        for name in test_names:
            self.assertEqual(
                process_vocab.match_process_to_bucket_py(name),
                process_vocab.match_process_to_bucket_uncompiled_py(name),
                f"Bucket mismatch on process name {name!r}",
            )
        self.assertTrue(process_vocab.is_protected_process("systemd"))
        self.assertTrue(process_vocab.is_protected_process("kworker/0:1"))
        self.assertFalse(process_vocab.is_protected_process("google-chrome"))

    def test_09_classifier_inplace_predict_parity_and_live_return_keys(self):
        pred = WorkloadPredictor()
        self.assertTrue(hasattr(pred, "_scaler_mean"))
        self.assertTrue(hasattr(pred, "_scaler_scale"))
        self.assertTrue(hasattr(pred, "_classes"))
        self.assertTrue(hasattr(pred, "_booster"))
        self.assertIn("inplace_predict", inspect.getsource(WorkloadPredictor.predict))

        rng = np.random.default_rng(2026)
        n_samples = 200
        X_raw = np.abs(rng.normal(loc=15.0, scale=10.0, size=(n_samples, len(pred.feature_columns))))
        X_raw[:, -3:] = rng.integers(0, 2, size=(n_samples, 3)).astype(np.float64)
        sample_df = pd.DataFrame(X_raw, columns=pred.feature_columns)

        # Baseline reference: scaler.transform -> xgb.predict_proba -> label_encoder.inverse_transform
        X_scaled_ref = pred.scaler.transform(sample_df)
        probs_ref = np.asarray(pred.xgb.predict_proba(X_scaled_ref), dtype=np.float64)
        classes_ref = [
            classifier.normalize_workload_label(c)
            for c in pred.label_encoder.inverse_transform(np.arange(probs_ref.shape[1]))
        ]

        # Compare both batch and single-row WorkloadPredictor.predict against baseline
        batch_out = pred.predict(sample_df)
        self.assertEqual(len(batch_out), n_samples)

        for idx in range(n_samples):
            single_out = pred.predict(sample_df.iloc[[idx]])
            ref_row = probs_ref[idx]
            ref_top_idx = int(np.argmax(ref_row))
            ref_label = classes_ref[ref_top_idx]

            # Raw inplace_predict probability parity within 1e-6
            fast_scaled = (X_raw[idx : idx + 1] - pred._scaler_mean) / pred._scaler_scale
            fast_probs = np.asarray(pred._booster.inplace_predict(fast_scaled), dtype=np.float64).reshape(-1)
            self.assertTrue(
                np.allclose(fast_probs, ref_row, atol=1e-6, rtol=0.0),
                f"Row {idx} probability mismatch: max diff={np.max(np.abs(fast_probs - ref_row))}",
            )
            # 100% label agreement
            self.assertEqual(single_out["workload"], ref_label)
            self.assertEqual(batch_out[idx]["workload"], ref_label)

        # Guardrail 2: Verify exact return keys of predict_live_workload for dashboard/data_provider.py
        expected_live_keys = {
            "workload",
            "workload_raw",
            "confidence",
            "confidence_pct",
            "probabilities",
            "probabilities_pct",
            "features",
            "model_type",
            "sample_count",
            "is_valid",
            "status",
        }
        with tempfile.TemporaryDirectory() as tmpdir:
            live_db = os.path.join(tmpdir, "live_fo.db")
            overhead._populate_benchmark_sqlite_db(live_db, total_sys_rows=40, n_proc_rows=10)
            live_res = predict_live_workload(db_path=live_db)
            self.assertEqual(set(live_res.keys()), expected_live_keys)
            self.assertTrue(live_res["is_valid"])
            self.assertEqual(live_res["status"], "ok")
        close_cached_read_connections()


class TestDaemonShutdownAndOverheadBenchmark(unittest.TestCase):
    """Requirements 10, 11, 12 & Acceptance Criteria 4, 5 & Guardrail 4."""

    def test_10_flag_anomaly_default_interval_and_daemon_t4_shutdown_under_2s(self):
        sig = inspect.signature(i_forest_predict.flag_anomaly)
        self.assertEqual(sig.parameters["poll_interval"].default, ANOMALY_CHECK_INTERVAL_SEC)
        self.assertEqual(ANOMALY_CHECK_INTERVAL_SEC, 120)

        daemon_src = inspect.getsource(cognios_as_daemon.run_daemon)
        self.assertIn('"stop_event": stop_event', daemon_src)
        self.assertIn('"poll_interval":', daemon_src)
        self.assertIn("t4.join(timeout=2)", daemon_src)

        # Spawn flag_anomaly in a real thread with poll_interval=120 and verify <2s stop_event exit
        stop_ev = threading.Event()
        with tempfile.TemporaryDirectory() as tmpdir:
            empty_db = os.path.join(tmpdir, "empty.db")
            db.create_connection(empty_db).close()
            t4 = threading.Thread(
                target=i_forest_predict.flag_anomaly,
                args=(lambda: (0, 0.9),),
                kwargs={
                    "stop_event": stop_ev,
                    "poll_interval": ANOMALY_CHECK_INTERVAL_SEC,
                    "db_path": empty_db,
                    "alert_writer": None,
                },
                daemon=True,
            )
            t4.start()
            time.sleep(0.15)  # Allow t4 to enter stop_event.wait(timeout=120)
            self.assertTrue(t4.is_alive())

            t_stop0 = time.perf_counter()
            stop_ev.set()
            t4.join(timeout=2.0)
            shutdown_elapsed = time.perf_counter() - t_stop0

            self.assertFalse(t4.is_alive(), "Thread t4 failed to terminate within 2 seconds")
            self.assertLess(shutdown_elapsed, 2.0)
            close_cached_os_doctor_connections()

    def test_11_overhead_sub_5ms_combined_latency_and_pure_python_pyproject(self):
        with contextlib.redirect_stdout(io.StringIO()):
            summary = overhead.run_osd(num_ticks=32, sqlite_rows=2_000)

        self.assertEqual(summary["models_loaded"], 4)
        self.assertEqual(summary["sklearn_warning_count"], 0)
        self.assertIn("mean_window_read_ms", summary)
        self.assertIn("mean_focusos_classify_ms", summary)
        self.assertIn("mean_osd_payload_ms", summary)
        self.assertIn("mean_tick_ms", summary)
        self.assertIn("mean_combined_inference_ms", summary)
        self.assertLess(summary["mean_osd_payload_ms"], 2.0)
        self.assertLess(
            summary["mean_combined_inference_ms"],
            5.0,
            f"Expected < 5.0 ms combined inference latency, got {summary['mean_combined_inference_ms']:.3f} ms",
        )

        pyproject_path = os.path.join(
            os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
            "pyproject.toml",
        )
        with open(pyproject_path, "r", encoding="utf-8") as fh:
            pyproject_text = fh.read().lower()
        for forbidden in ("maturin", "setuptools-rust", "pyo3", "cython", "pybind11", "cmake"):
            self.assertNotIn(forbidden, pyproject_text)


if __name__ == "__main__":
    unittest.main()
