"""Tests for Rust RollingIQRCalibrator & StatefulKernelGuardrails parity,
SQLite reservoir/quantile persistence across restarts, rate-limited background refits
with atomic model/scaler swaps, and cold-start coupled CPU+NVMe distributions.
"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import json
import os
import shutil
import sqlite3
import tempfile
import threading
import time
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

import cognios_as_daemon
import config
from config import OS_DOCTOR_MODELS_DIR, WORKLOADS
from focusos.kernel import force_python_fallback, is_rust_kernel_active
from focusos.state_manager import WorkloadState
from os_doctor import alerts_db, i_forest_predict, llm_layer, rule_diagnosis
from os_doctor.featuring import (
    HOST_CALIBRATED_FEATURES,
    ML_FEATURES,
    StatefulKernelGuardrails,
    evaluate_kernel_guardrails,
    load_scaler,
)
from os_doctor.i_forest_predict import (
    BackgroundHostRefitter,
    JsonIsolationForest,
    RollingIQRCalibrator,
    evaluate_anomaly_tick,
    flag_anomaly,
    load_available_models,
    verify_forest_manifest_entry,
)
from os_doctor.i_forest_train import (
    MANIFEST_FILENAME,
    fit_and_export_from_dataframe,
)
from os_doctor.os_doctor_db import (
    CALIBRATOR_STATE_TABLE,
    HOST_RESERVOIR_TABLE,
    append_host_reservoir_row,
    generate_linux_workload_dataframe,
    get_host_reservoir_count,
    load_calibrator_state,
    load_host_reservoir_dataframe,
    resolve_os_doctor_db_path,
)


def _copy_workloads_to_tmpdir(tmpdir: str) -> dict[int, dict]:
    """Copy shipped OS Doctor model artifacts into an isolated temp directory."""
    shutil.copy2(
        os.path.join(OS_DOCTOR_MODELS_DIR, MANIFEST_FILENAME),
        os.path.join(tmpdir, MANIFEST_FILENAME),
    )
    cfg: dict[int, dict] = {}
    for wid, entry in WORKLOADS.items():
        m_dst = os.path.join(tmpdir, os.path.basename(entry["model_path"]))
        s_dst = os.path.join(tmpdir, os.path.basename(entry["scaler_path"]))
        j_src = os.path.splitext(entry["model_path"])[0] + ".json"
        j_dst = os.path.splitext(m_dst)[0] + ".json"
        shutil.copy2(entry["model_path"], m_dst)
        shutil.copy2(entry["scaler_path"], s_dst)
        if os.path.exists(j_src):
            shutil.copy2(j_src, j_dst)
        cfg[wid] = {
            "name": entry["name"],
            "table": entry["table"],
            "model_path": m_dst,
            "scaler_path": s_dst,
        }
    return cfg


class TestRustCalibratorAndPersistence(unittest.TestCase):
    def setUp(self):
        self.assertTrue(is_rust_kernel_active(), "focusos_kernel Rust module must be active")

    def test_01_rust_vs_python_rolling_iqr_calibrator_1e6_parity(self):
        """RustRollingIQRCalibrator matches pure-Python NumPy quantiles, blending, and shrinkage within 1e-6."""
        scaler = load_scaler(WORKLOADS[2]["scaler_path"])
        df_coding, _ = generate_linux_workload_dataframe(2, n_rows=256, seed=91)

        rs_cal = RollingIQRCalibrator(window_size=40, min_ticks=5, warmup_ticks=20, max_blend=0.80)
        with force_python_fallback():
            py_cal = RollingIQRCalibrator(window_size=40, min_ticks=5, warmup_ticks=20, max_blend=0.80)

        self.assertIsNotNone(rs_cal._rust_calibrator)
        self.assertIsNone(py_cal._rust_calibrator)

        # Saturated ticks rejected identically by both Rust and Python
        sat_vec = df_coding.iloc[0].to_numpy(dtype=np.float64, copy=True)
        sat_vec[ML_FEATURES.index("cpu_usage_percent")] = 96.0
        self.assertFalse(rs_cal.record_healthy_tick(2, sat_vec))
        with force_python_fallback():
            self.assertFalse(py_cal.record_healthy_tick(2, sat_vec))

        # Feed 55 ticks (exceeding window_size=40 to test ring-buffer eviction & bidirectional shrinkage)
        for i in range(55):
            row = df_coding.iloc[i].to_numpy(dtype=np.float64, copy=True)
            row[ML_FEATURES.index("memory_percent")] = 21.0 + (i % 5) * 0.25
            row[ML_FEATURES.index("cpu_usage_percent")] = 18.0 + (i % 7) * 0.6
            self.assertTrue(rs_cal.record_healthy_tick(2, row))
            with force_python_fallback():
                self.assertTrue(py_cal.record_healthy_tick(2, row))

            rs_c, rs_s = rs_cal.effective_center_and_scale(2, scaler)
            with force_python_fallback():
                py_c, py_s = py_cal.effective_center_and_scale(2, scaler)
            np.testing.assert_allclose(rs_c, py_c, atol=1e-6, rtol=0.0)
            np.testing.assert_allclose(rs_s, py_s, atol=1e-6, rtol=0.0)

        # Quantile summary matches within 1e-6
        rs_q = rs_cal.quantile_summary(2)
        with force_python_fallback():
            py_q = py_cal.quantile_summary(2)
        self.assertEqual(rs_q["sample_count"], 40)
        self.assertEqual(py_q["sample_count"], 40)
        for key in ("q25", "median", "q75", "iqr"):
            np.testing.assert_allclose(rs_q[key], py_q[key], atol=1e-6, rtol=0.0)

        # Transform parity within 1e-6 (including mid-lifecycle force_python_fallback)
        eval_mat = df_coding.iloc[60:80].to_numpy(dtype=np.float64)
        rs_scaled = rs_cal.transform(2, eval_mat, scaler)
        with force_python_fallback():
            py_scaled = py_cal.transform(2, eval_mat, scaler)
            rs_fallback_scaled = rs_cal.transform(2, eval_mat, scaler)
        np.testing.assert_allclose(rs_scaled, py_scaled, atol=1e-6, rtol=0.0)
        np.testing.assert_allclose(rs_scaled, rs_fallback_scaled, atol=1e-6, rtol=0.0)

        # Bidirectional shrinkage confirmed: memory_percent scale shrank below static scaler scale
        mem_idx = ML_FEATURES.index("memory_percent")
        rs_c, rs_s = rs_cal.effective_center_and_scale(2, scaler)
        self.assertLess(rs_s[mem_idx], scaler.scale_[mem_idx])
        self.assertGreaterEqual(rs_s[mem_idx], 2.0)

    def test_02_rust_vs_python_stateless_and_stateful_kernel_guardrails_1e6_parity(self):
        """Stateless & stateful Rust kernel guardrails match pure-Python fallback identically (<= 1e-6)."""
        scenarios = [
            # 0. Clean low-load DVFS downclock (0 thermal events -> must NOT trigger)
            {"cpu_usage_percent": 4.5, "cpu_frequency_deviation": -850.0, "thermal_throttling_events": 0.0},
            # 1. Thermal throttle event (triggers + arms thermal DVFS cooldown)
            {"cpu_usage_percent": 42.0, "thermal_throttling_events": 1.0},
            # 2. Immediate post-throttle freq sag at low load (caught by stateful thermal context)
            {"cpu_usage_percent": 15.0, "cpu_frequency_deviation": -720.0, "thermal_throttling_events": 0.0},
            # 3-5. Sustained FD leak (12.0 < 25.0 single-tick threshold -> fires on tick 3)
            {"open_fds_gradient": 12.0},
            {"open_fds_gradient": 12.5},
            {"open_fds_gradient": 13.0},
            # 6-8. Sustained RAM saturation (90.0 < 93.0 -> fires on tick 3)
            {"memory_percent": 90.0},
            {"memory_percent": 90.5},
            {"memory_percent": 91.0},
            # 9-10. Combined RAM>=85% + swap_out>=0.5 -> fires on tick 2
            {"memory_percent": 86.0, "swap_out_rate": 0.8},
            {"memory_percent": 87.0, "swap_out_rate": 0.9},
            # 11-13. Persistent single D-state task -> fires on tick 3
            {"uninterruptible_d_state_count": 1.0},
            {"uninterruptible_d_state_count": 1.0},
            {"uninterruptible_d_state_count": 1.0},
            # 14. Clean recovery tick resets streaks
            {"cpu_usage_percent": 12.0, "memory_percent": 40.0},
        ]

        # Stateless parity across every scenario
        for row in scenarios:
            rs_single = evaluate_kernel_guardrails(row)
            with force_python_fallback():
                py_single = evaluate_kernel_guardrails(row)
            self.assertEqual(rs_single["triggered"], py_single["triggered"])
            self.assertAlmostEqual(rs_single["guardrail_score"], py_single["guardrail_score"], delta=1e-6)
            self.assertEqual(rs_single["violations"], py_single["violations"])

        # Stateful multi-tick parity across full sequence
        rs_stateful = StatefulKernelGuardrails(persistence_ticks=3, dvfs_thermal_cooldown=3)
        with force_python_fallback():
            py_stateful = StatefulKernelGuardrails(persistence_ticks=3, dvfs_thermal_cooldown=3)
        self.assertIsNotNone(rs_stateful._rust_eval)
        self.assertIsNone(py_stateful._rust_eval)

        results = []
        for idx, row in enumerate(scenarios):
            rs_out = rs_stateful.evaluate(row)
            with force_python_fallback():
                py_out = py_stateful.evaluate(row)
            self.assertEqual(rs_out["triggered"], py_out["triggered"], f"Mismatch at tick {idx}")
            self.assertAlmostEqual(
                rs_out["guardrail_score"], py_out["guardrail_score"], delta=1e-6, msg=f"Score mismatch at tick {idx}"
            )
            self.assertEqual(rs_out["violations"], py_out["violations"], f"Violations mismatch at tick {idx}")
            self.assertEqual(
                rs_out["persistence_counts"], py_out["persistence_counts"], f"Counts mismatch at tick {idx}"
            )
            results.append(rs_out)

        # Verify expected stateful triggers
        self.assertFalse(results[0]["triggered"])  # low-load idle DVFS ignored
        self.assertTrue(results[1]["triggered"])   # thermal throttle
        self.assertTrue(results[2]["triggered"])   # post-throttle DVFS sag caught
        self.assertFalse(results[3]["triggered"])  # FD leak tick 1
        self.assertFalse(results[4]["triggered"])  # FD leak tick 2
        self.assertTrue(results[5]["triggered"])   # FD leak tick 3
        self.assertTrue(results[8]["triggered"])   # RAM saturation tick 3
        self.assertTrue(results[10]["triggered"])  # RAM+swap tick 2
        self.assertTrue(results[13]["triggered"])  # D-state tick 3
        self.assertFalse(results[14]["triggered"]) # clean recovery

        rs_stateful.reset()
        with force_python_fallback():
            py_stateful.reset()
        self.assertEqual(rs_stateful.get_persistence_counts(), py_stateful.get_persistence_counts())

    def test_03_sqlite_reservoir_cap_and_calibrator_restart_persistence(self):
        """Confirmed host reservoirs cap strictly at <=1024 rows/workload and calibrator state survives restart."""
        df_coding, ts_coding = generate_linux_workload_dataframe(2, n_rows=260, seed=123)
        scaler = load_scaler(WORKLOADS[2]["scaler_path"])

        with tempfile.TemporaryDirectory() as tmpdir:
            osd_db = os.path.join(tmpdir, "os_doctor.db")

            # 1. Verify strict <= 1024 cap (and custom cap enforcement) on reservoir table
            cal = RollingIQRCalibrator(
                window_size=30,
                min_ticks=5,
                warmup_ticks=15,
                max_blend=0.80,
                db_path=osd_db,
                reservoir_cap=1024,
            )
            for i in range(45):
                row = df_coding.iloc[i].to_numpy(dtype=np.float64, copy=True)
                row[ML_FEATURES.index("memory_percent")] = 24.0 + (i % 4) * 0.3
                self.assertTrue(cal.record_healthy_tick(2, row, timestamp=ts_coding[i]))

            self.assertEqual(get_host_reservoir_count(osd_db, 2), 45)
            self.assertEqual(cal.sample_count(2), 30)
            self.assertEqual(cal.total_confirmed_ticks(2), 45)

            pre_center, pre_scale = cal.effective_center_and_scale(2, scaler)
            pre_summary = cal.quantile_summary(2)

            # 2. Simulate daemon restart: fresh RollingIQRCalibrator restores identical state from SQLite
            restarted = RollingIQRCalibrator(
                window_size=30,
                min_ticks=5,
                warmup_ticks=15,
                max_blend=0.80,
                db_path=osd_db,
            )
            self.assertEqual(restarted.sample_count(2), 30)
            self.assertEqual(restarted.total_confirmed_ticks(2), 45)
            post_center, post_scale = restarted.effective_center_and_scale(2, scaler)
            post_summary = restarted.quantile_summary(2)

            np.testing.assert_allclose(pre_center, post_center, atol=1e-12, rtol=0.0)
            np.testing.assert_allclose(pre_scale, post_scale, atol=1e-12, rtol=0.0)
            for key in ("q25", "median", "q75", "iqr"):
                np.testing.assert_allclose(pre_summary[key], post_summary[key], atol=1e-12, rtol=0.0)

            # Verify persisted SQLite table columns directly
            persisted = load_calibrator_state(osd_db)
            self.assertIn(2, persisted)
            self.assertEqual(persisted[2]["sample_count"], 30)
            self.assertEqual(len(persisted[2]["median"]), len(HOST_CALIBRATED_FEATURES))

            # 3. Verify strict <= 1024 reservoir cap when exceeding 1024 rows
            sample_row = df_coding.iloc[0].to_numpy(dtype=np.float64).tolist()
            conn = sqlite3.connect(osd_db)
            cols_sql = ", ".join(["workload_id", "timestamp", *ML_FEATURES])
            placeholders = ", ".join("?" for _ in range(2 + len(ML_FEATURES)))
            conn.executemany(
                f"INSERT INTO {HOST_RESERVOIR_TABLE} ({cols_sql}) VALUES ({placeholders})",
                [[0, f"2026-12-08T00:00:{i:04d}+00:00", *sample_row] for i in range(1050)],
            )
            conn.commit()
            conn.close()

            # Appending 1 more row enforces the <= 1024 cap cleanly
            final_cnt = append_host_reservoir_row(osd_db, 0, sample_row, max_rows=2000)
            self.assertEqual(final_cnt, 1024)
            self.assertEqual(get_host_reservoir_count(osd_db, 0), 1024)
            loaded_df = load_host_reservoir_dataframe(osd_db, 0)
            self.assertEqual(len(loaded_df), 1024)
            self.assertEqual(list(loaded_df.columns), ML_FEATURES)

    def test_04_background_refit_triggers_at_256_ticks_and_atomically_swaps_rust_forest(self):
        """Once 256 confirmed ticks accumulate, BackgroundHostRefitter fits & atomically swaps JSON/RustIsolationForest."""
        df_host, ts_host = generate_linux_workload_dataframe(2, n_rows=270, seed=314)
        # Shift host memory footprint distinctly to ~23% RAM so scaler adaptation is observable
        df_host["memory_percent"] = np.clip(23.0 + (np.arange(len(df_host)) % 7 - 3) * 0.4, 18.0, 28.0)

        with tempfile.TemporaryDirectory() as tmpdir:
            wl_cfg = _copy_workloads_to_tmpdir(tmpdir)
            osd_db = os.path.join(tmpdir, "os_doctor.db")
            models = load_available_models(workloads_cfg=wl_cfg)
            models_lock = threading.RLock()
            cal = RollingIQRCalibrator(
                window_size=60,
                min_ticks=5,
                warmup_ticks=15,
                max_blend=0.80,
                db_path=osd_db,
            )
            refitter = BackgroundHostRefitter(
                os_doctor_db_path=osd_db,
                models=models,
                calibrator=cal,
                workloads_cfg=wl_cfg,
                models_lock=models_lock,
                min_rows=256,
                cooldown_sec=3600.0,
                min_new_rows=64,
            )

            orig_model = models[2]["model"]
            orig_scaler = models[2]["scaler"]
            mem_idx = ML_FEATURES.index("memory_percent")
            orig_mem_center = float(orig_scaler.center_[mem_idx])

            # Seed 255 confirmed rows directly into reservoir + calibrator state
            conn = sqlite3.connect(osd_db)
            from os_doctor.os_doctor_db import init_host_persistence_tables
            init_host_persistence_tables(conn)
            cols_sql = ", ".join(["workload_id", "timestamp", *ML_FEATURES])
            placeholders = ", ".join("?" for _ in range(2 + len(ML_FEATURES)))
            conn.executemany(
                f"INSERT INTO {HOST_RESERVOIR_TABLE} ({cols_sql}) VALUES ({placeholders})",
                [
                    [2, ts_host[i], *[float(v) for v in df_host.iloc[i].tolist()]]
                    for i in range(255)
                ],
            )
            conn.commit()
            conn.close()

            # Before 256 rows: refit must NOT schedule
            self.assertEqual(get_host_reservoir_count(osd_db, 2), 255)
            self.assertFalse(refitter.maybe_schedule_refit(2))

            # 256th confirmed healthy tick via evaluate_anomaly_tick triggers background refit
            tick_df = df_host.iloc[[255]][ML_FEATURES]
            res = evaluate_anomaly_tick(
                raw_df=tick_df,
                metadata={"timestamp": ts_host[255]},
                workload_id=2,
                focusos_confidence=0.92,
                models=models,
                calibrator=cal,
                persist_alert=False,
                models_lock=models_lock,
                refitter=refitter,
            )
            self.assertFalse(res["is_anomaly"])

            # Concurrent scoring while background refit runs must never fail
            for j in range(256, 265):
                conc_res = evaluate_anomaly_tick(
                    raw_df=df_host.iloc[[j]][ML_FEATURES],
                    metadata={"timestamp": ts_host[j]},
                    workload_id=2,
                    focusos_confidence=0.92,
                    models=models,
                    calibrator=cal,
                    persist_alert=False,
                    models_lock=models_lock,
                    refitter=refitter,
                )
                self.assertIn("is_anomaly", conc_res)

            refitter.wait_for_pending(timeout=30.0)

            self.assertEqual(refitter.refit_count(2), 1)
            with models_lock:
                swapped = models[2]
            self.assertEqual(swapped.get("generation"), 1)
            self.assertIsNot(swapped["model"], orig_model)
            self.assertIsNot(swapped["scaler"], orig_scaler)
            self.assertIsInstance(swapped["model"], JsonIsolationForest)
            self.assertIsNotNone(swapped["model"]._rust_forest)

            # New scaler adapted to the host's ~23% RAM baseline
            new_mem_center = float(swapped["scaler"].center_[mem_idx])
            self.assertLess(abs(new_mem_center - 23.0), abs(orig_mem_center - 23.0))

            # Manifest and JSON forest integrity verified on disk
            entry = verify_forest_manifest_entry(wl_cfg[2]["model_path"], 2, "coding")
            self.assertIn("json_sha256", entry)

            # Rate-limiting: immediate second refit attempt blocked by cooldown
            self.assertFalse(refitter.maybe_schedule_refit(2))

            # Refit metadata persisted in SQLite
            persisted_state = load_calibrator_state(osd_db)
            self.assertGreater(persisted_state[2]["last_refit_epoch"], 0.0)
            self.assertGreaterEqual(persisted_state[2]["last_refit_row_count"], 256)

    def test_05_cold_start_coupled_cpu_nvme_distributions_and_llm_alert_contract(self):
        """Cold-start baselines exhibit realistic CPU+NVMe coupling and stateful guardrail alerts keep llm_layer contract."""
        # 1. Verify positive correlation in coupled CPU+NVMe cold-start distributions
        df_coding, _ = generate_linux_workload_dataframe(2, n_rows=512, seed=42)
        corr_cpu_runq = float(df_coding["cpu_usage_percent"].corr(df_coding["nr_running_per_core"]))
        corr_cpu_ctx = float(df_coding["cpu_usage_percent"].corr(df_coding["involuntary_context_switch_rate"]))
        corr_nvme_lat = float(df_coding["disk_read_mb_s"].corr(df_coding["io_latency"]))
        corr_nvme_psi = float(df_coding["disk_write_mb_s"].corr(df_coding["io_psi_some_avg10"]))
        corr_cpu_nvme = float(df_coding["cpu_usage_percent"].corr(df_coding["disk_read_mb_s"]))

        self.assertGreater(corr_cpu_runq, 0.30)
        self.assertGreater(corr_cpu_ctx, 0.25)
        self.assertGreater(corr_nvme_lat, 0.35)
        self.assertGreater(corr_nvme_psi, 0.30)
        self.assertGreater(corr_cpu_nvme, 0.12)

        # 2. Cold-start model trained on coupled distributions scores coupled CPU+NVMe bursts cleanly
        with tempfile.TemporaryDirectory() as tmpdir:
            m_path = os.path.join(tmpdir, "iso_forest_coding.json")
            s_path = os.path.join(tmpdir, "scaler_coding.json")
            fit_and_export_from_dataframe(2, df_coding, model_path=m_path, scaler_path=s_path)
            wl_cfg = {2: {"name": "coding", "table": "os_doctor_train_c", "model_path": m_path, "scaler_path": s_path}}
            models = load_available_models(workloads_cfg=wl_cfg)
            cal = RollingIQRCalibrator()

            coupled_burst = df_coding.median(numeric_only=True).to_dict()
            coupled_burst.update({
                "cpu_usage_percent": 58.0,
                "nr_running_per_core": 1.25,
                "involuntary_context_switch_rate": 1150.0,
                "disk_read_mb_s": 4.2,
                "disk_write_mb_s": 3.8,
                "io_latency": 2.4,
                "io_psi_some_avg10": 1.6,
                "cpu_iowait_time": 1.8,
            })
            burst_res = evaluate_anomaly_tick(
                raw_df=pd.DataFrame([coupled_burst], columns=ML_FEATURES),
                metadata={"timestamp": "2026-12-08T01:00:00+00:00"},
                workload_id=2,
                focusos_confidence=0.90,
                models=models,
                calibrator=cal,
                persist_alert=False,
            )
            self.assertFalse(burst_res["is_anomaly"], f"Coupled CPU+NVMe burst falsely flagged: {burst_res}")

            # 3. Stateful guardrail alert (sustained FD leak) preserves llm_layer.py alert JSON contract
            temp_alerts_db = os.path.join(tmpdir, "alerts.db")
            guardrails = StatefulKernelGuardrails(persistence_ticks=3, dvfs_thermal_cooldown=3)
            fd_leak_row = df_coding.median(numeric_only=True).to_dict()
            fd_leak_row["open_fds_gradient"] = 14.0
            meta = {
                "timestamp": "2026-12-08T01:05:00+00:00",
                "cpu_1_pid": 8888,
                "cpu_1_name": "leaker_worker",
                "cpu_1_cpu_peak": 24.0,
                "ram_1_pid": 8888,
                "ram_1_name": "leaker_worker",
                "ram_1_peak": 780.0,
                "ram_1_open_fds": 2048,
            }
            with patch.object(alerts_db, "ALERTS_DB_PATH", temp_alerts_db), \
                 patch.object(llm_layer, "ALERTS_DB_PATH", temp_alerts_db), \
                 patch.object(llm_layer, "call_llm", return_value=None), \
                 patch.object(llm_layer, "notify_critical", lambda *a, **k: None):
                llm_layer._recent_calls.clear()
                last_res = None
                for _ in range(3):
                    last_res = evaluate_anomaly_tick(
                        raw_df=pd.DataFrame([fd_leak_row], columns=ML_FEATURES),
                        metadata=meta,
                        workload_id=2,
                        focusos_confidence=0.90,
                        models=models,
                        calibrator=cal,
                        persist_alert=True,
                        guardrails=guardrails,
                    )
                self.assertTrue(last_res["is_anomaly"])
                self.assertTrue(last_res["guardrail_triggered"])
                self.assertEqual(len(last_res["payload"]["raw"]), 24)
                self.assertEqual(len(last_res["payload"]["scaled"]), 24)

                conn = alerts_db.create_connection(temp_alerts_db)
                try:
                    llm_layer.init_diagnoses_table(conn)
                    undiagnosed = llm_layer.fetch_undiagnosed_alerts(conn)
                    self.assertEqual(len(undiagnosed), 1)
                    alert_id, meta_json, data_json = undiagnosed[0]
                    llm_layer.process_alert(conn, alert_id, meta_json, data_json)
                    diag_cnt = conn.execute("SELECT COUNT(*) FROM diagnoses").fetchone()[0]
                    self.assertEqual(diag_cnt, 1)
                finally:
                    conn.close()

    def test_06_host_models_dir_override_and_serialized_tick_persistence(self):
        """load_available_models prefers valid HOST_WORKLOADS and concurrent record_healthy_tick stays consistent."""
        df_coding, ts_coding = generate_linux_workload_dataframe(2, n_rows=260, seed=77)
        df_coding["memory_percent"] = 27.5
        mem_idx = ML_FEATURES.index("memory_percent")

        with tempfile.TemporaryDirectory() as tmpdir:
            host_dir = os.path.join(tmpdir, "host_models")
            os.makedirs(host_dir, exist_ok=True)
            m_host = os.path.join(host_dir, "iso_forest_coding.json")
            s_host = os.path.join(host_dir, "scaler_coding.json")
            fit_and_export_from_dataframe(2, df_coding, model_path=m_host, scaler_path=s_host)

            custom_host_cfg = {
                wid: {
                    "name": entry["name"],
                    "table": entry["table"],
                    "model_path": os.path.join(host_dir, os.path.basename(entry["model_path"])),
                    "scaler_path": os.path.join(host_dir, os.path.basename(entry["scaler_path"])),
                }
                for wid, entry in WORKLOADS.items()
            }
            with patch.object(config, "HOST_WORKLOADS", custom_host_cfg):
                loaded = load_available_models()
            self.assertEqual(sorted(loaded.keys()), [0, 1, 2, 3])
            self.assertAlmostEqual(float(loaded[2]["scaler"].center_[mem_idx]), 27.5, places=1)

            # Corrupt host override falls back cleanly to shipped baseline
            with open(m_host, "wb") as fh:
                fh.write(b"corrupted")
            with patch.object(config, "HOST_WORKLOADS", custom_host_cfg):
                fallback_loaded = load_available_models()
            self.assertGreater(float(fallback_loaded[2]["scaler"].center_[mem_idx]), 27.5)

            # Concurrent persisted healthy ticks remain serialized and ordered
            osd_db = os.path.join(tmpdir, "os_doctor.db")
            cal = RollingIQRCalibrator(window_size=24, min_ticks=5, db_path=osd_db)
            rows = [df_coding.iloc[i].to_numpy(dtype=np.float64, copy=True) for i in range(16)]
            with ThreadPoolExecutor(max_workers=4) as pool:
                list(pool.map(lambda i: cal.record_healthy_tick(2, rows[i], timestamp=ts_coding[i]), range(16)))
            self.assertEqual(cal.total_confirmed_ticks(2), 16)
            self.assertEqual(get_host_reservoir_count(osd_db, 2), 16)
            persisted = load_calibrator_state(osd_db)
            self.assertEqual(persisted[2]["total_confirmed_ticks"], 16)
            self.assertEqual(persisted[2]["sample_count"], 16)

    def test_07_daemon_sync_populates_calibrator_and_reloads_host_models(self):
        """FocusOS daemon state sync unblocks calibrator ticks and flag_anomaly/rule_diagnosis reload HOST_WORKLOADS."""
        df_coding, ts_coding = generate_linux_workload_dataframe(2, n_rows=260, seed=91)
        df_coding["memory_percent"] = 27.5
        mem_idx = ML_FEATURES.index("memory_percent")

        prev_id, prev_conf = cognios_as_daemon._get_workload_for_doctor()
        prev_rule_bases = llm_layer._rule_baselines
        prev_rule_sig = llm_layer._rule_baselines_sig
        try:
            # 1. IDLE & rule-confirmed workloads yield >= 0.65 confidence; OBSERVING resets conf to 0.0
            self.assertEqual(
                cognios_as_daemon.sync_doctor_workload_from_state(
                    {"state": WorkloadState.IDLE, "workload": "IDLE", "score": 0.0, "ml_confidence": 0.0}
                ),
                (0, 0.70),
            )
            self.assertEqual(
                cognios_as_daemon.sync_doctor_workload_from_state(
                    {"state": WorkloadState.CONFIRMED, "workload": "CODING", "score": 0.84, "ml_confidence": 0.0}
                ),
                (2, 0.84),
            )
            self.assertEqual(
                cognios_as_daemon.sync_doctor_workload_from_state(
                    {"state": WorkloadState.CONFIRMED, "workload": "CODING", "score": 0.42, "ml_confidence": 0.99}
                ),
                (2, 0.42),
            )
            self.assertEqual(
                cognios_as_daemon.sync_doctor_workload_from_state(
                    {"state": WorkloadState.OBSERVING, "workload": "GAMING", "score": 0.60, "ml_confidence": 0.0}
                ),
                (2, 0.0),
            )
            self.assertEqual(
                cognios_as_daemon.sync_doctor_workload_from_state(
                    {"state": WorkloadState.OPTIMIZED, "workload": "CODING", "score": 0.84, "ml_confidence": 0.0}
                ),
                (2, 0.84),
            )
            self.assertEqual(cognios_as_daemon._get_workload_for_doctor(), (2, 0.84))

            with tempfile.TemporaryDirectory() as tmpdir:
                host_dir = os.path.join(tmpdir, "host_models")
                os.makedirs(host_dir, exist_ok=True)
                custom_host_cfg = {}
                for wid, entry in WORKLOADS.items():
                    df_w, _ = generate_linux_workload_dataframe(wid, n_rows=260, seed=91 + wid)
                    if wid == 2:
                        df_w["memory_percent"] = 27.5
                    m_path = os.path.join(host_dir, os.path.basename(entry["model_path"]))
                    s_path = os.path.join(host_dir, os.path.basename(entry["scaler_path"]))
                    fit_and_export_from_dataframe(wid, df_w, model_path=m_path, scaler_path=s_path)
                    custom_host_cfg[wid] = {
                        "name": entry["name"],
                        "table": entry["table"],
                        "model_path": m_path,
                        "scaler_path": s_path,
                    }

                osd_db = os.path.join(tmpdir, "os_doctor.db")
                temp_db = os.path.join(tmpdir, "telemetry.db")
                healthy_row = df_coding.median(numeric_only=True).to_dict()
                raw_df = pd.DataFrame([healthy_row], columns=ML_FEATURES)
                loaded_snapshots = []
                real_loader = i_forest_predict.load_available_models

                def spy_loader(workloads_cfg=None):
                    res = real_loader(workloads_cfg=workloads_cfg)
                    loaded_snapshots.append((workloads_cfg, res))
                    return res

                recorded_alerts = []
                with patch.object(config, "HOST_WORKLOADS", custom_host_cfg), \
                     patch.object(i_forest_predict, "load_available_models", side_effect=spy_loader), \
                     patch.object(
                         i_forest_predict,
                         "get_inference_payload_predict",
                         return_value=(raw_df, np.zeros((1, len(ML_FEATURES))), {"sys_id": 1, "timestamp": ts_coding[0]}),
                     ):
                    flag_anomaly(
                        get_workload_id=cognios_as_daemon._get_workload_for_doctor,
                        max_ticks=1,
                        poll_interval=0.0,
                        db_path=temp_db,
                        os_doctor_db_path=osd_db,
                        alert_writer=lambda payload, meta: recorded_alerts.append((payload, meta)),
                        enable_host_refit=False,
                    )

                self.assertEqual(len(loaded_snapshots), 1)
                self.assertIsNone(loaded_snapshots[0][0])
                self.assertAlmostEqual(float(loaded_snapshots[0][1][2]["scaler"].center_[mem_idx]), 27.5, places=1)
                self.assertEqual(recorded_alerts, [])
                self.assertEqual(get_host_reservoir_count(osd_db, 2), 1)

                # 2. rule_diagnosis & llm_layer pick up host baselines and hot-reload when host scaler changes
                with patch.object(config, "HOST_WORKLOADS", custom_host_cfg):
                    llm_layer._rule_baselines = None
                    llm_layer._rule_baselines_sig = None
                    baselines = rule_diagnosis.load_all_baselines()
                    self.assertAlmostEqual(baselines[2]["center"]["memory_percent"], 27.5, places=1)
                    cached = llm_layer._get_rule_baselines()
                    self.assertAlmostEqual(cached[2]["center"]["memory_percent"], 27.5, places=1)
        finally:
            with cognios_as_daemon._doctor_workload_lock:
                cognios_as_daemon._current_doctor_workload["id"] = prev_id
                cognios_as_daemon._current_doctor_workload["confidence"] = prev_conf
            llm_layer._rule_baselines = prev_rule_bases
            llm_layer._rule_baselines_sig = prev_rule_sig

    def test_08_canonical_os_doctor_db_path_and_calibration_health(self):
        """Canonical OS_DOCTOR_DB_PATH resolves consistently across config, os_doctor_db, and dashboard health."""
        from dashboard import data_provider as dp

        expected_root = os.path.join(config.BASE_DIR, "os_doctor.db")
        self.assertEqual(config.OS_DOCTOR_DB_PATH, expected_root)
        self.assertEqual(resolve_os_doctor_db_path(), expected_root)
        self.assertEqual(dp._resolve_os_doctor_db_path(), expected_root)

        df_idle, ts_idle = generate_linux_workload_dataframe(0, n_rows=256, seed=17)
        with tempfile.TemporaryDirectory() as tmpdir:
            osd_db = os.path.join(tmpdir, "nested", "os_doctor.db")
            with patch.object(config, "OS_DOCTOR_DB_PATH", osd_db):
                dp.clear_dashboard_caches()
                self.assertEqual(resolve_os_doctor_db_path(), osd_db)
                self.assertEqual(dp._resolve_os_doctor_db_path(), osd_db)

                before_status = dp.get_os_doctor_calibration_status()
                self.assertFalse(before_status["exists"])
                self.assertEqual(before_status["calibrated_ticks"], 0)
                self.assertEqual(before_status["reservoir_rows"], 0)

                cal = RollingIQRCalibrator(window_size=24, min_ticks=5, db_path=osd_db)
                for idx in range(6):
                    cal.record_healthy_tick(0, df_idle.iloc[idx].to_numpy(dtype=np.float64), timestamp=ts_idle[idx])

                dp.clear_dashboard_caches()
                after_status = dp.get_os_doctor_calibration_status()
                self.assertTrue(after_status["exists"])
                self.assertEqual(after_status["os_doctor_db_path"], osd_db)
                self.assertEqual(after_status["reservoir_rows"], 6)
                self.assertEqual(after_status["calibrated_ticks"], 6)
                self.assertEqual(after_status["workloads"][0]["total_confirmed_ticks"], 6)

                daemon_status = dp.get_daemon_status()
                self.assertEqual(daemon_status["os_doctor_db_path"], osd_db)
                self.assertTrue(daemon_status["os_doctor_db_exists"])

                summary = dp.get_os_doctor_summary_stats()
                self.assertEqual(summary["os_doctor_db_path"], osd_db)
                self.assertTrue(summary["os_doctor_db_exists"])
                self.assertEqual(summary["reservoir_rows"], 6)
                self.assertEqual(summary["calibrated_ticks"], 6)
            dp.clear_dashboard_caches()


if __name__ == "__main__":
    unittest.main()
