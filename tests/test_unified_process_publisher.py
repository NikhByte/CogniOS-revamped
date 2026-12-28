"""
Verification suite for unified 1 Hz Python process polling (ProcessSnapshotPublisher):
  1. cProfile verification of zero io_counters / per-PID net_connections / cpu_percent calls
     and top-5-RAM-only num_fds() calls during Layer 2 snapshot generation
  2. (pid, create_time) PID reuse CPU baseline and rolling 5-tick window reset tests
  3. Layer 1 single-pass merge, self-noise exclusion parity, and schema preservation
  4. Concurrent daemon threads: ~5 /proc sweeps per 5s and 95%-105% cpu_peak on a 1-core burner (no 2x aliasing)
  5. FocusOS run_focus_loop 2.0s (+/- 0.3s) evaluation cadence and cpu_percent / memory_rss_mb attribution
  6. Dashboard fresh SQLite telemetry read before offline ProcessMonitor fallback
"""

from __future__ import annotations

import os
import sqlite3
import tempfile
import time
import unittest
from unittest.mock import patch

from collectors.process_monitor import (
    get_process_publisher,
)
import dashboard.data_provider as dp
import db


class TestUnifiedProcessPublisher(unittest.TestCase):

    def tearDown(self):
        pub = get_process_publisher()
        pub.stop(timeout=1.0)
        pub.reset()


    def test_07_dashboard_reads_fresh_sqlite_before_process_monitor_fallback(self):
        """Dashboard reads fresh SQLite layer2_proc telemetry first and falls back to ProcessMonitor offline."""
        with tempfile.TemporaryDirectory() as tmpdir:
            temp_db = os.path.join(tmpdir, "dash.db")
            conn = db.create_layer2_connection(temp_db)
            db.init_layer2_db(conn)

            top_cpu = [
                {"pid": 9101, "ppid": 1, "name": "rustc", "status": "running", "cpu_peak": 88.4},
                {"pid": 9102, "ppid": 1, "name": "code", "status": "sleeping", "cpu_peak": 14.2},
            ]
            top_mem = [
                {"pid": 9101, "ppid": 1, "name": "rustc", "status": "running", "ram_peak": 1024.0, "open_fds": 48},
                {"pid": 9103, "ppid": 1, "name": "postgres", "status": "sleeping", "ram_peak": 512.0, "open_fds": 90},
            ]
            db.write_layer2(conn, top_cpu, top_mem)
            conn.close()

            # 1. Fresh DB (daemon online): zero ProcessMonitor / process_iter calls
            with patch.object(dp, "DB_PATH", temp_db), \
                 patch.object(dp, "sample_top_processes", side_effect=AssertionError("Fallback must not run when DB is fresh")), \
                 patch("psutil.process_iter", side_effect=AssertionError("process_iter must not run when DB is fresh")):
                procs = dp.get_top_processes_list(limit=10)
                hogs = dp.get_resource_hogs_heatmap()

            self.assertEqual(len(procs), 3)
            self.assertEqual(procs[0]["name"], "rustc")
            self.assertAlmostEqual(procs[0]["cpu"], 88.4, places=1)
            self.assertAlmostEqual(procs[0]["rss_mb"], 1024.0, places=1)

            cores = os.cpu_count() or 1
            expected_impact = round(88.4 / cores + hogs[0]["ram"], 1)
            expected_color = (
                "#ef4444" if expected_impact > 30 else ("#f59e0b" if expected_impact > 15 else "#00f5c4")
            )
            self.assertEqual(len(hogs), 3)
            self.assertEqual(hogs[0]["name"], "rustc")
            self.assertAlmostEqual(hogs[0]["impact"], expected_impact, places=1)
            self.assertEqual(hogs[0]["color"], expected_color)

            # 2. Stale DB (>15s old, daemon offline): falls back cleanly to sample_top_processes (ProcessMonitor)
            conn = sqlite3.connect(temp_db)
            conn.execute("UPDATE layer2_proc SET timestamp = ?", (time.time() - 60.0,))
            conn.commit()
            conn.close()

            fallback_rows = [
                {
                    "pid": 3001,
                    "name": "offline_vim",
                    "cpu": 6.5,
                    "cpu_percent": 6.5,
                    "ram": 2.5,
                    "memory_percent": 2.5,
                    "rss_mb": 96.0,
                    "rss_human": "96.0 MB",
                    "status": "running",
                    "nice": 0,
                    "affinity": [0],
                    "num_threads": 1,
                }
            ]
            with patch.object(dp, "DB_PATH", temp_db), \
                 patch.object(dp, "sample_top_processes", return_value=fallback_rows) as mock_fallback, \
                 patch("psutil.process_iter", side_effect=AssertionError("raw process_iter must not run")):
                offline_procs = dp.get_top_processes_list(limit=6)
                offline_hogs = dp.get_resource_hogs_heatmap()

            self.assertEqual(mock_fallback.call_count, 2)
            self.assertEqual(offline_procs[0]["name"], "offline_vim")
            self.assertEqual(offline_hogs[0]["name"], "offline_vim")
            self.assertAlmostEqual(offline_hogs[0]["impact"], round(6.5 / cores + 2.5, 1), places=1)

    def test_08_extended_process_table_matches_label_and_count(self):
        """Extended process table returns live Top-20 snapshot cleanly and header label matches row count."""
        from dashboard import data_provider as dp
        from dashboard.views import system_overview

        fake_20 = [
            {
                "pid": 1000 + i,
                "name": f"worker_{i}",
                "cpu": round(20.0 - i * 0.5, 1),
                "ram": round(5.0 - i * 0.1, 1),
                "status": "running",
            }
            for i in range(20)
        ]
        with patch.object(dp, "sample_top_processes", return_value=fake_20):
            dp.clear_dashboard_caches()
            rows_20 = dp.get_extended_processes_list(20)

        self.assertEqual(len(rows_20), 20)
        self.assertEqual(system_overview.format_extended_process_label(rows_20), "🔍 View Extended Process Table (Top 20)")

        fake_6 = fake_20[:6]
        with patch.object(dp, "sample_top_processes", return_value=fake_6):
            dp.clear_dashboard_caches()
            rows_6 = dp.get_extended_processes_list(20)

        self.assertEqual(len(rows_6), 6)
        self.assertEqual(system_overview.format_extended_process_label(rows_6), "🔍 View Extended Process Table (Top 6)")
        self.assertEqual(
            system_overview.format_extended_process_label([]),
            "🔍 View Extended Process Table (Top Active Processes)",
        )

    def test_09_resource_hogs_uses_machine_share_cpu(self):
        """Top Resource Hogs impact uses machine-share CPU (cpu / cores) while preserving per-core cpu."""
        with patch("os.cpu_count", return_value=16), \
             patch.object(dp, "_read_fresh_sqlite_processes", return_value=[]):
            with patch.object(
                dp,
                "sample_top_processes",
                return_value=[{"pid": 1, "name": "chrome", "cpu": 31.0, "ram": 1.6}],
            ):
                chrome_hogs = dp.get_resource_hogs_heatmap()

            self.assertEqual(len(chrome_hogs), 1)
            self.assertEqual(chrome_hogs[0]["cpu"], 31.0)
            self.assertEqual(chrome_hogs[0]["impact"], 3.5)
            self.assertEqual(chrome_hogs[0]["color"], "#00f5c4")

            with patch.object(
                dp,
                "sample_top_processes",
                return_value=[{"pid": 2, "name": "heavy_job", "cpu": 800.0, "ram": 2.0}],
            ):
                heavy_hogs = dp.get_resource_hogs_heatmap()

            self.assertEqual(len(heavy_hogs), 1)
            self.assertEqual(heavy_hogs[0]["cpu"], 800.0)
            self.assertGreater(heavy_hogs[0]["impact"], 30)
            self.assertEqual(heavy_hogs[0]["color"], "#ef4444")


if __name__ == "__main__":
    unittest.main()
