"""Tests that the OS Doctor anomaly gauge ignores stale alerts."""

from __future__ import annotations

import json
import os
import sqlite3
import tempfile
import time
import unittest
from unittest.mock import patch

import config
from dashboard import data_provider as dp
from dashboard import sqlite_queries


def _create_alerts_db(db_path: str, timestamp: float, anomaly_score: float = 0.17) -> None:
    conn = sqlite3.connect(db_path)
    try:
        conn.execute(
            "CREATE TABLE alerts ("
            "id INTEGER PRIMARY KEY, timestamp REAL, metadata TEXT, data TEXT"
            ")"
        )
        conn.execute(
            "INSERT INTO alerts (timestamp, metadata, data) VALUES (?, ?, ?)",
            (timestamp, "{}", json.dumps({"anomaly_score": anomaly_score})),
        )
        conn.commit()
    finally:
        conn.close()


class DashboardGaugeAgeTests(unittest.TestCase):
    def test_stale_alert_ignored_by_anomaly_inputs(self):
        now = 1_750_000_000.0
        with tempfile.TemporaryDirectory() as tmpdir:
            stale_db = os.path.join(tmpdir, "stale.db")
            _create_alerts_db(stale_db, now - 3600)

            score, has_alert, _l1, _l2 = sqlite_queries.fetch_os_doctor_anomaly_inputs(
                stale_db,
                "",
                max_age_sec=300.0,
                now=now,
            )
            self.assertIs(has_alert, False)
            self.assertEqual(score, 0)

    def test_recent_alert_drives_anomaly_inputs(self):
        now = 1_750_000_000.0
        with tempfile.TemporaryDirectory() as tmpdir:
            fresh_db = os.path.join(tmpdir, "fresh.db")
            _create_alerts_db(fresh_db, now - 10)

            score, has_alert, _l1, _l2 = sqlite_queries.fetch_os_doctor_anomaly_inputs(
                fresh_db,
                "",
                max_age_sec=300.0,
                now=now,
            )
            self.assertIs(has_alert, True)
            self.assertEqual(score, 55)

    def test_dashboard_gauge_returns_nominal_for_stale_alert(self):
        now = time.time()
        with tempfile.TemporaryDirectory() as tmpdir:
            stale_db = os.path.join(tmpdir, "alerts_stale.db")
            fresh_db = os.path.join(tmpdir, "alerts_fresh.db")
            telem_db = os.path.join(tmpdir, "telem.db")
            osd_db = os.path.join(tmpdir, "osd.db")
            _create_alerts_db(stale_db, now - 3600)
            _create_alerts_db(fresh_db, now - 10)

            with (
                patch.object(config, "DB_PATH", telem_db),
                patch.object(config, "OS_DOCTOR_DB_PATH", osd_db),
                patch.object(config, "OS_DOCTOR_BASELINE_PATH", os.path.join(tmpdir, "missing.json")),
                patch.object(config, "OS_DOCTOR_GAUGE_MAX_AGE_SEC", 300),
            ):
                with patch.object(config, "ALERTS_DB_PATH", stale_db):
                    dp.clear_dashboard_caches()
                    stale_gauge = dp.get_os_doctor_anomaly_score()
                    self.assertEqual(stale_gauge["score"], 0)
                    self.assertEqual(stale_gauge["status"], "WARMING UP")

                # Populate enough L1/L2 rows to leave cold start -> stale alert yields NOMINAL
                conn = sqlite3.connect(telem_db)
                try:
                    conn.execute("CREATE TABLE layer1_sys (id INTEGER PRIMARY KEY)")
                    conn.execute("CREATE TABLE layer2_proc (id INTEGER PRIMARY KEY)")
                    conn.executemany("INSERT INTO layer1_sys DEFAULT VALUES", [() for _ in range(30)])
                    conn.executemany("INSERT INTO layer2_proc DEFAULT VALUES", [() for _ in range(6)])
                    conn.commit()
                finally:
                    conn.close()

                with patch.object(config, "ALERTS_DB_PATH", stale_db):
                    dp.clear_dashboard_caches()
                    nominal_gauge = dp.get_os_doctor_anomaly_score()
                    self.assertEqual(nominal_gauge["score"], 0)
                    self.assertEqual(nominal_gauge["status"], "NOMINAL")

                with patch.object(config, "ALERTS_DB_PATH", fresh_db):
                    dp.clear_dashboard_caches()
                    fresh_gauge = dp.get_os_doctor_anomaly_score()
                    self.assertEqual(fresh_gauge["score"], 55)
                    self.assertEqual(fresh_gauge["status"], "ELEVATED RISK")
            dp.clear_dashboard_caches()


if __name__ == "__main__":
    unittest.main()
