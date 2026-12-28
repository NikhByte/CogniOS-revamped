"""Parity, regression, rolling IQR, kernel guardrail, and contract tests for OS Doctor."""
from datetime import datetime, timedelta, timezone
import json
import os
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

import config
import db
from os_doctor import alerts_db, llm_layer, explain as explain_mod
from os_doctor.featuring import (
    ML_FEATURES,
)


class TestOSDoctorBaselines(unittest.TestCase):
    """End-to-end validation of Linux baselines, rolling IQR calibration, and kernel guardrails."""






    def test_06_config_dead_shims_pruned_and_linux_diagnosis_guidance(self):
        """Dead MODEL_PATH/SCALER_PATH shims are pruned and macOS Activity Monitor guidance is replaced."""
        self.assertFalse(hasattr(config, "MODEL_PATH"))
        self.assertFalse(hasattr(config, "SCALER_PATH"))

        macos_terms = ("Activity Monitor", "Time Machine", "Spotlight", "Disk Utility", "iStatMenus")
        for key, (title, cause, action) in explain_mod.EXPLANATIONS.items():
            for term in macos_terms:
                self.assertNotIn(term, f"{title} {cause} {action}", f"macOS term in {key}")

    def test_09_alerts_db_downstream_contract_llm_layer_and_dashboard(self):
        """Alerts from the detector process cleanly in llm_layer and dashboard."""
        import dashboard.data_provider as dp

        from os_doctor.detector import Detector, HostBaseline

        def _row(**vals):
            row = {name: 0.0 for name in ML_FEATURES}
            row.update(cpu_usage_percent=30.0, memory_percent=50.0)
            row.update(vals)
            return np.array([row[name] for name in ML_FEATURES])

        # Two different hard-rule alerts (D-state + I/O stall, and memory pressure)
        guardrail_row = _row(uninterruptible_d_state_count=5.0, io_psi_full_avg10=14.0)
        if_row = _row(memory_psi_full_avg10=12.0, memory_percent=97.0)

        metadata = {
            "timestamp": "2026-12-05T03:00:00+00:00",
            "cpu_1_pid": 31337,
            "cpu_1_ppid": 1,
            "cpu_1_name": "cargo_build",
            "cpu_1_status": "disk-sleep",
            "cpu_1_cpu_peak": 88.5,
            "ram_1_pid": 31337,
            "ram_1_ppid": 1,
            "ram_1_name": "cargo_build",
            "ram_1_status": "disk-sleep",
            "ram_1_peak": 1420.0,
            "ram_1_open_fds": 512,
        }

        with tempfile.TemporaryDirectory() as tmpdir:
            temp_alerts_db = os.path.join(tmpdir, "alerts.db")
            with patch.object(alerts_db, "ALERTS_DB_PATH", temp_alerts_db), \
                 patch.object(llm_layer, "ALERTS_DB_PATH", temp_alerts_db), \
                 patch.object(dp, "ALERTS_DB_PATH", temp_alerts_db), \
                 patch.object(llm_layer, "notify_critical", lambda *a, **k: None), \
                 patch.object(
                     llm_layer,
                     "call_llm",
                     return_value=json.dumps({
                         "cause": "Processes blocked in D-state under heavy block I/O stall.",
                         "suggested_action": "Inspect stuck tasks with 'iotop -o' and 'ps -eo stat,pid,comm'.",
                     }),
                 ):
                llm_layer._recent_calls.clear()

                for vec in (if_row, guardrail_row):
                    detector = Detector(baseline=HostBaseline(capacity=50, min_samples=40))
                    payload = detector.check(vec)
                    self.assertIsNotNone(payload)
                    self.assertIn("raw", payload)
                    self.assertIn("scaled", payload)
                    self.assertLess(payload["anomaly_score"], 0.0)
                    alerts_db.write_to_alerts_table(payload, metadata)

                conn = alerts_db.create_connection(temp_alerts_db)
                llm_layer.init_diagnoses_table(conn)
                undiagnosed = llm_layer.fetch_undiagnosed_alerts(conn)
                self.assertEqual(len(undiagnosed), 2)

                for alert_id, meta_json, data_json in undiagnosed:
                    llm_layer.process_alert(conn, alert_id, meta_json, data_json)
                conn.close()

                score_info = dp.get_os_doctor_anomaly_score()
                self.assertGreater(score_info["score"], 45)
                diagnoses = dp.get_os_doctor_diagnoses(limit=10)
                self.assertEqual(len(diagnoses), 2)
                self.assertIn("uninterruptible_d_state_count", diagnoses[0]["raw_metrics"])
                self.assertIn("uninterruptible_d_state_count", diagnoses[0]["scaled_metrics"])




    def test_13_ui_status_states_and_cpu_time_split(self):
        """Dashboard sidebar badge, OS Doctor warmup/host-adapted states, and CPU User/Sys bar use real telemetry."""
        import db
        from dashboard import app as dash_app
        from dashboard import data_provider as dp
        from dashboard.views import os_doctor_view

        self.assertIn("DAEMON ONLINE", dash_app.render_sidebar_daemon_badge({"is_running": True}))
        self.assertIn("DAEMON IDLE", dash_app.render_sidebar_daemon_badge({"is_running": False}))
        self.assertEqual(os_doctor_view.compute_cpu_time_split(8.0, 2.0), (80.0, 20.0))
        self.assertEqual(os_doctor_view.compute_cpu_time_split("N/A", "N/A"), (0.0, 0.0))

        with tempfile.TemporaryDirectory() as tmpdir:
            temp_alerts = os.path.join(tmpdir, "alerts.db")
            temp_telem = os.path.join(tmpdir, "telemetry.db")
            temp_osd = os.path.join(tmpdir, "os_doctor.db")
            conn = db.create_connection(temp_telem)
            db.init_layer2_db(conn)
            conn.close()

            with patch.object(config, "ALERTS_DB_PATH", temp_alerts), \
                 patch.object(config, "DB_PATH", temp_telem), \
                 patch.object(config, "OS_DOCTOR_DB_PATH", temp_osd), \
                 patch.object(config, "OS_DOCTOR_BASELINE_PATH", os.path.join(tmpdir, "missing_baseline.json")):
                dp.clear_dashboard_caches()
                warmup_info = dp.get_os_doctor_anomaly_score()
                self.assertEqual(warmup_info["score"], 0)
                self.assertEqual(warmup_info["status"], "WARMING UP")
                self.assertEqual(warmup_info["baseline_mode"], "Learning")

                from os_doctor import detector
                baseline_file = os.path.join(tmpdir, "baseline.json")
                with patch.object(config, "OS_DOCTOR_BASELINE_PATH", baseline_file):
                    rng = np.random.default_rng(0)
                    base = detector.HostBaseline(capacity=100, min_samples=10)
                    for _ in range(10):
                        base.add(rng.random(len(detector.ML_FEATURES)))
                    base.save(baseline_file)
                    dp.clear_dashboard_caches()
                    learned_info = dp.get_os_doctor_anomaly_score()
                    self.assertEqual(learned_info["status"], "NOMINAL")
                    self.assertEqual(learned_info["baseline_mode"], "Learned")
            dp.clear_dashboard_caches()

    def test_14_os_doctor_30s_warmup_scores_without_2min_wait(self):
        """OS Doctor begins scoring once 30 contiguous L1 ticks and 6 L2 rows exist instead of waiting 2 full minutes."""
        from os_doctor.featuring import get_inference_payload_predict

        with tempfile.TemporaryDirectory() as tmpdir:
            telem_db = os.path.join(tmpdir, "warmup30.db")
            conn = db.create_connection(telem_db)
            db.init_layer2_db(conn)
            base_dt = datetime.now(timezone.utc) - timedelta(seconds=35)
            for i in range(30):
                ts_iso = (base_dt + timedelta(seconds=i)).isoformat()
                db.write_layer1(
                    conn, ts_iso, 15.0, 2400.0, 100.0 + i, 20.0, 800.0, 1.0, 120.0 + i,
                    1000, 35.0, 4e9, 4e9, 1e9, 2e8, 0.0, 0, 0, 25.0, 0.1, 0.1, 1.0, 1.0,
                    0.4, 0.3, 0.2, 120, 2, 118, 0, 50.0, 55.0, 80.0, 0.1, 100, 100, 10, 10, 0, 0, "[]", 10,
                )
            for j in range(6):
                ep = (base_dt + timedelta(seconds=j * 5 + 2)).timestamp()
                conn.execute(
                    "INSERT INTO layer2_proc (timestamp, cpu_1_pid, cpu_1_name, cpu_1_cpu_peak, ram_1_pid, ram_1_name) "
                    "VALUES (?, 1234, 'code', 18.0, 1234, 'code')",
                    (ep,),
                )
            conn.commit()
            conn.close()

            raw_df, _, meta = get_inference_payload_predict(telem_db, now=base_dt + timedelta(seconds=31))
            self.assertIsNotNone(raw_df)
            self.assertIsNotNone(meta)
            self.assertEqual(meta["cpu_1_name"], "code")


if __name__ == "__main__":
    unittest.main()
