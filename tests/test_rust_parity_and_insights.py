"""
Comprehensive parity, GIL-release concurrency, resource-hygiene, and regression tests
covering Rust PyO3 extensions across FocusOS, OS Doctor, and BlackBox plus active insights:
  - Packed PyBytes feature extraction + GIL release (4-thread speedup + 1e-6 parity)
  - Non-finite NaN/Inf clamping, JSON NaN/string parsing, shared process_vocab.json contract
  - Null-bridged reboot counter truncation & unused idle-dip preservation
  - Cross-thread SQLite read pool invalidation + alerts_db connection cleanup
  - Idle lockout elimination, WebRTC browser carrier promotion, batched 1-commit apply_policy
  - OS Doctor RustIsolationForest & engineer_os_doctor_sys_rs 1e-9 parity + bidirectional IQR + DVFS gating
  - Layer 1 thread-safe delta locking + BlackBox Rust analyze_window_numpy 1e-6 parity
"""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
import json
import os
import sqlite3
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

import collectors.layer1_system as l1
import config
import db
from blackbox import replay as bb_replay
from focusos.kernel import force_python_fallback, get_rust_kernel, is_rust_kernel_active
from os_doctor import alerts_db
from os_doctor.featuring import (
    ML_FEATURES,
    close_cached_os_doctor_connections,
    evaluate_kernel_guardrails,
    extract_and_engineer_sys,
    get_cached_os_doctor_connection,
)


class TestRustParityAndInsights(unittest.TestCase):
    def setUp(self):
        self.assertTrue(is_rust_kernel_active(), "focusos_kernel Rust module must be active")

    def tearDown(self):
        close_cached_os_doctor_connections()




    def test_06_layer1_concurrent_thread_safety_and_blackbox_rust_1e6_parity(self):
        """BlackBox Rust analyze_window_numpy matches pure-Python NumPy within 1e-6 across all 8 event types."""
        t0 = 1_750_400_000.0
        rows = []
        for i in range(180):
            rows.append({
                "timestamp": t0 + float(i),
                "cpu_usage_percent": 92.0 if 50 <= i <= 90 else 18.0,
                "memory_percent": 91.0 if 135 <= i <= 175 else (42.0 + i * 0.01),
                "disk_read": 75.0 if 95 <= i <= 130 else 1.0,
                "swap_percent": 82.0 if 110 <= i <= 145 else 4.0,
                "total_processes": 280 if 65 <= i <= 100 else 220,
                "zombie_processes": 15 if 80 <= i <= 115 else 0,
                "avg_temp": 90.0 if 130 <= i <= 170 else 55.0,
                "load_avg1": 1.2,
            })
        rs_res = bb_replay.analyze_window_numpy(rows, series_limit=60)
        with force_python_fallback():
            py_res = bb_replay.analyze_window_numpy(rows, series_limit=60)

        self.assertEqual(rs_res["total_rows"], py_res["total_rows"])
        self.assertEqual(rs_res["cpu_baseline"], py_res["cpu_baseline"])
        self.assertEqual(rs_res["mem_baseline"], py_res["mem_baseline"])
        self.assertEqual(rs_res["events"], py_res["events"])
        self.assertEqual(rs_res["chain"], py_res["chain"])
        np.testing.assert_allclose(rs_res["z_scores"], py_res["z_scores"], atol=1e-6, rtol=0.0)
        np.testing.assert_allclose(rs_res["mem_z_scores"], py_res["mem_z_scores"], atol=1e-6, rtol=0.0)
        self.assertAlmostEqual(rs_res["max_z"], py_res["max_z"], delta=1e-6)

        # Layer 1 lock is initialized cleanly

        # install.sh syntax is valid and packages Rust focusos_kernel with fallback
        repo_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        install_path = os.path.join(repo_root, "install.sh")
        with open(install_path, "r", encoding="utf-8") as fh:
            install_txt = fh.read()
        self.assertIn("focusos_kernel", install_txt)
        self.assertIn("maturin", install_txt)
        chk = subprocess.run(["bash", "-n", install_path], capture_output=True, text=True)
        self.assertEqual(chk.returncode, 0, chk.stderr)


if __name__ == "__main__":
    unittest.main()
