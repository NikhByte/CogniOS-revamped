"""Automated parity, multi-core calibration, and contract tests for FocusOS."""

from collections import deque
import json
import os
import re
import subprocess
import sys
import tempfile
import time
import unittest
from unittest.mock import patch

import pandas as pd

import config
import db
from collectors.layer1_system import collect_layer1_metrics
from focusos.attribution import (
    compute_cpu_attribution,
    compute_evidence_score,
    compute_ram_attribution,
    compute_workload_score,
)
from focusos.feature_engineer import FEATURE_COLUMNS, extract_features
from focusos.models.classifier import (
    EXPECTED_CLASSES,
    WorkloadPredictor,
    predict_live_workload,
)
from focusos.optimisation import apply_policy
from focusos.policy import get_policy
from focusos.rules.process_vocab import (
    PROTECTED_NAMES,
    WORKLOAD_BUCKETS,
    is_protected_process,
    match_process_to_bucket,
)
from focusos.rules.rule_engine import evaluate, reset_history
from focusos.sliding_window import get_window_from_db
from focusos.state_manager import WorkloadState, WorkloadStateManager
from os_doctor.i_forest_predict import _get_default_workload_id, _parse_workload_input
from os_doctor.rule_diagnosis import compute_confidence


class _MockProc:
    def __init__(self, pid: int, name: str, nice_val: int = 0):
        self.pid = pid
        self.info = {"pid": pid, "name": name}
        self._nice = nice_val
        self.affinity = []

    def nice(self, val=None):
        if val is not None:
            self._nice = val
        return self._nice

    def cpu_affinity(self, aff=None):
        if aff is not None:
            self.affinity = list(aff)
        return self.affinity

    def create_time(self):
        return 1000.0


class TestFocusOSCalibrationAndParity(unittest.TestCase):
    def setUp(self):
        reset_history()
        self._orig_attr_thresh = config.RULE_ATTRIBUTION_THRESHOLD
        self._orig_min_ev = config.RULE_MIN_EVIDENCE_SCORE
        self._orig_overrides_path = config.CONFIG_OVERRIDES_PATH

    def tearDown(self):
        config.RULE_ATTRIBUTION_THRESHOLD = self._orig_attr_thresh
        config.RULE_MIN_EVIDENCE_SCORE = self._orig_min_ev
        config.CONFIG_OVERRIDES_PATH = self._orig_overrides_path
        config._LAST_OVERRIDES_MTIME = None
        reset_history()

    def test_01_gcc_cc1plus_resolves_to_compilation_across_4_and_16_cores(self):
        """Active gcc and cc1plus builds with open browser resolve to COMPILATION (nice -10) on 4-core and 16-core hosts."""
        procs = [
            {"pid": 301, "name": "gcc", "cpu_percent": 45.0, "memory_rss_mb": 220.0},
            {"pid": 302, "name": "cc1plus", "cpu_percent": 35.0, "memory_rss_mb": 310.0},
            {"pid": 303, "name": "google-chrome", "cpu_percent": 5.0, "memory_rss_mb": 850.0},
        ]
        legacy_ml_override = {
            "workload": "VIDEO_CALL",
            "confidence": 0.926,
            "is_valid": True,
            "probabilities": {"video_call": 0.926, "coding": 0.074},
        }

        for core_count in (4, 16):
            with self.subTest(core_count=core_count):
                hist = deque(maxlen=8)
                sm = WorkloadStateManager(persistence_count=3)
                sys_metrics = {
                    "cpu_usage_percent": 85.0,
                    "memory_used": 8000.0,
                    "core_count": core_count,
                }
                state = None
                for _ in range(3):
                    scores = evaluate(procs, sys_metrics, bucket_history=hist)
                    state = sm.update(scores, sys_metrics, ml_inference=legacy_ml_override)

                self.assertEqual(state["workload"], "COMPILATION")
                self.assertNotEqual(state["workload"], "VIDEO_CALL")
                self.assertEqual(state["state"], WorkloadState.CONFIRMED)
                self.assertEqual(sorted(state["target_pids"]), [301, 302])
                self.assertNotIn(303, state["target_pids"])

                pol = get_policy(state["workload"])
                self.assertEqual(pol["target_bucket_nice"], -10)

                p_gcc = _MockProc(301, "gcc", 0)
                p_cc1 = _MockProc(302, "cc1plus", 0)
                p_chrome = _MockProc(303, "google-chrome", 0)
                with patch("psutil.process_iter", return_value=[p_gcc, p_cc1, p_chrome]), \
                     patch("focusos.optimisation.is_protected", return_value=False), \
                     patch("focusos.optimisation.save_original", return_value=True):
                    apply_policy(pol, state, conn=None)

                self.assertEqual(p_gcc.nice(), -10)
                self.assertEqual(p_cc1.nice(), -10)
                self.assertEqual(p_chrome.nice(), 7)

    def test_02_single_thread_ffmpeg_16_core_retains_media_processing_and_nice_minus_8(self):
        """Single-threaded ffmpeg on a 16-core host retains MEDIA_PROCESSING and receives nice -8."""
        # Part A: End-to-end evaluate -> WorkloadStateManager -> apply_policy on 16-core profile
        procs = [
            {"pid": 4401, "name": "ffmpeg", "cpu_percent": 95.0, "memory_rss_mb": 420.0},
            {"pid": 4402, "name": "chrome", "cpu_percent": 6.0, "memory_rss_mb": 650.0},
        ]
        sys_16 = {"cpu_usage_percent": 38.0, "memory_used": 16000.0, "core_count": 16}
        hist = deque(maxlen=8)
        sm = WorkloadStateManager(persistence_count=3)

        state = None
        for _ in range(3):
            scores = evaluate(procs, sys_16, bucket_history=hist)
            state = sm.update(
                scores,
                sys_16,
                ml_inference={"workload": "BROWSING", "confidence": 0.88, "is_valid": True},
            )

        self.assertEqual(state["workload"], "MEDIA_PROCESSING")
        self.assertEqual(state["state"], WorkloadState.CONFIRMED)
        self.assertEqual(state["target_pids"], [4401])

        pol = get_policy(state["workload"])
        self.assertEqual(pol["target_bucket_nice"], -8)

        p_ffmpeg = _MockProc(4401, "ffmpeg", 0)
        p_chrome = _MockProc(4402, "chrome", 0)
        with patch("psutil.process_iter", return_value=[p_ffmpeg, p_chrome]), \
             patch("focusos.optimisation.is_protected", return_value=False), \
             patch("focusos.optimisation.save_original", return_value=True), \
             patch("focusos.optimisation.get_cores", return_value=([0, 1, 2, 3], [12, 13, 14, 15])):
            actions = apply_policy(pol, state, conn=None)

        self.assertEqual(p_ffmpeg.nice(), -8)
        self.assertEqual(p_ffmpeg.cpu_affinity(), [0, 1, 2, 3])
        self.assertEqual(p_chrome.nice(), 5)
        self.assertTrue(any(a["pid"] == 4401 and "nice -> -8" in a["action"] for a in actions))

        # Part B: Direct audit scenario (score 0.2681) with legacy BROWSING ML payload
        sm_audit = WorkloadStateManager(persistence_count=3)
        audit_eval = {
            "MEDIA_PROCESSING": {
                "cpu_attribution": 0.2511,
                "ram_attribution": 0.025,
                "evidence_score": 0.6,
                "score": 0.2681,
                "process_count": 1,
                "matched_processes": [
                    {"pid": 4401, "name": "ffmpeg", "cpu_percent": 95.0, "memory_rss_mb": 400.0}
                ],
            }
        }
        for _ in range(3):
            st_audit = sm_audit.update(
                audit_eval,
                {"cpu_usage_percent": 25.0, "core_count": 16},
                ml_inference={"workload": "BROWSING", "confidence": 0.89, "is_valid": True},
            )
        self.assertEqual(st_audit["workload"], "MEDIA_PROCESSING")
        self.assertEqual(st_audit["state"], WorkloadState.CONFIRMED)
        self.assertEqual(st_audit["target_pids"], [4401])

    def test_03_dynamic_attribution_threshold_and_min_evidence_gating(self):
        """Updates to RULE_ATTRIBUTION_THRESHOLD via save_config_overrides change candidate confirmation."""
        with tempfile.TemporaryDirectory() as tmpdir:
            config.CONFIG_OVERRIDES_PATH = os.path.join(tmpdir, "config_overrides.json")
            config._LAST_OVERRIDES_MTIME = None

            # Set high attribution threshold (0.80) as if tuned in dashboard/app.py
            config.save_config_overrides({"RULE_ATTRIBUTION_THRESHOLD": 0.80})

            sm = WorkloadStateManager(persistence_count=3)
            procs = [
                {"pid": 501, "name": "gcc", "cpu_percent": 50.0, "memory_rss_mb": 250.0},
                {"pid": 502, "name": "cc1plus", "cpu_percent": 10.0, "memory_rss_mb": 200.0},
            ]
            sys_metrics = {"cpu_usage_percent": 90.0, "memory_used": 8000.0, "core_count": 1}
            hist = deque(maxlen=8)

            # cpu_attribution is 60/90 = 0.6667 (< 0.80) -> must stay OBSERVING even after 3 cycles
            for _ in range(3):
                scores = evaluate(procs, sys_metrics, bucket_history=hist)
                state = sm.update(scores, sys_metrics)
            self.assertEqual(state["workload"], "COMPILATION")
            self.assertEqual(state["state"], WorkloadState.OBSERVING)

            # Lower slider to 0.50 -> next cycle immediately confirms COMPILATION
            time.sleep(0.01)
            config.save_config_overrides({"RULE_ATTRIBUTION_THRESHOLD": 0.50})
            scores = evaluate(procs, sys_metrics, bucket_history=hist)
            state_confirmed = sm.update(scores, sys_metrics)
            self.assertEqual(state_confirmed["state"], WorkloadState.CONFIRMED)

            # Raise slider to 0.85 -> demotes back to OBSERVING
            time.sleep(0.01)
            config.save_config_overrides({"RULE_ATTRIBUTION_THRESHOLD": 0.85})
            scores = evaluate(procs, sys_metrics, bucket_history=hist)
            state_demoted = sm.update(scores, sys_metrics)
            self.assertEqual(state_demoted["state"], WorkloadState.OBSERVING)

            # Verify RULE_MIN_EVIDENCE_SCORE blocks confirmation when raised above combined evidence
            config.save_config_overrides({
                "RULE_ATTRIBUTION_THRESHOLD": 0.40,
                "RULE_MIN_EVIDENCE_SCORE": 6.0,
            })
            scores = evaluate(procs, sys_metrics, bucket_history=hist)
            self.assertFalse(scores["COMPILATION"]["qualifies"])
            state_ev_gated = sm.update(scores, sys_metrics)
            self.assertEqual(state_ev_gated["state"], WorkloadState.OBSERVING)

    def test_04_first_cycle_one_eighth_persistence_and_8_cycle_rolling_history(self):
        """First-cycle processes receive 1/8 (0.125) persistence_ratio and ramp across 8 cycles."""
        # Direct attribution default check
        s_default = compute_workload_score(0.8, 0.2, 1.5)
        s_eighth = compute_workload_score(0.8, 0.2, 1.5, persistence_ratio=1.0 / 8.0)
        s_full = compute_workload_score(0.8, 0.2, 1.5, persistence_ratio=1.0)
        self.assertEqual(s_default, s_eighth)
        self.assertLess(s_default, s_full)

        # Rolling 8-cycle history in rule_engine.evaluate
        procs = [{"pid": 601, "name": "gcc", "cpu_percent": 75.0, "memory_rss_mb": 250.0}]
        sys_metrics = {"cpu_usage_percent": 80.0, "memory_used": 4000.0, "core_count": 4}
        hist = deque(maxlen=8)

        ratios = []
        cycle_scores = []
        for _ in range(8):
            res = evaluate(procs, sys_metrics, bucket_history=hist)
            ratios.append(res["COMPILATION"]["persistence_ratio"])
            cycle_scores.append(res["COMPILATION"]["score"])

        self.assertEqual(ratios[0], 0.125)
        self.assertEqual(ratios[3], 0.5)
        self.assertEqual(ratios[7], 1.0)
        self.assertGreater(cycle_scores[-1], cycle_scores[0])

        # Verify inactive buckets get 0.0 persistence_ratio
        res_now = evaluate(procs, sys_metrics, bucket_history=hist)
        self.assertEqual(res_now["BROWSING"]["persistence_ratio"], 0.0)

    def test_05_target_pids_strictly_filtered_to_winning_bucket(self):
        """Only PIDs matching the winning workload bucket are placed in target_pids."""
        sm = WorkloadStateManager(persistence_count=2)
        mixed_eval = {
            "COMPILATION": {
                "cpu_attribution": 0.75,
                "ram_attribution": 0.25,
                "evidence_score": 2.0,
                "score": 0.72,
                "process_count": 2,
                "matched_processes": [
                    {"pid": 701, "name": "gcc", "cpu_percent": 50.0, "memory_rss_mb": 200.0},
                    {"pid": 702, "name": "chrome", "cpu_percent": 15.0, "memory_rss_mb": 400.0},
                    {"pid": 703, "name": "ffmpeg", "cpu_percent": 10.0, "memory_rss_mb": 300.0},
                    {"pid": 704, "name": "systemd", "cpu_percent": 5.0, "memory_rss_mb": 50.0},
                ],
            }
        }
        st = sm.update(mixed_eval, {"cpu_usage_percent": 80.0})
        self.assertEqual(st["workload"], "COMPILATION")
        self.assertEqual(st["target_pids"], [701])

    def test_06_memory_psi_some_avg10_persisted_and_extracted(self):
        """memory_psi_some_avg10 is collected, persisted in layer1_sys, and read by feature_engineer."""
        self.assertIn("memory_psi_some_avg10", db.LAYER1_NEW_COLUMNS)

        live_m = collect_layer1_metrics()
        self.assertIn("memory_psi_some_avg10", live_m)

        with tempfile.TemporaryDirectory() as tmpdir:
            test_db = os.path.join(tmpdir, "psi_test.db")
            conn = db.create_connection(test_db)
            now_epoch = time.time()
            try:
                for idx in range(5):
                    ts_iso = time.strftime(
                        "%Y-%m-%dT%H:%M:%S+00:00",
                        time.gmtime(now_epoch - (4 - idx)),
                    )
                    db.write_layer1(
                        conn,
                        ts_iso,
                        42.0, 2400.0, 10.0 + idx, 2.0 + idx * 0.2, 80.0, 0.5, 12.0, 1000 + idx * 100,
                        55.0, 4096 * 1024 * 1024, 4096 * 1024 * 1024, 512 * 1024 * 1024, 128 * 1024 * 1024,
                        5.0, 0, 0,
                        40.0, 1.5, 2.5, 10, 20,
                        1.2, 1.0, 0.8, 250, 2, 248, 0,
                        52.0, 56.0, 88.0,
                        0.15, 10000 + idx * 2048, 20000 + idx * 4096, 100, 200, 0, 0,
                        json.dumps([["gcc", 55.0], ["cc1plus", 30.0]]),
                        600,
                        cpu_psi_some_avg10=3.25,
                        memory_psi_some_avg10=1.75,
                        memory_psi_full_avg10=0.40,
                        io_psi_some_avg10=2.50,
                        io_psi_full_avg10=0.80,
                        udp_tcp_ratio=0.12,
                    )
            finally:
                conn.close()

            win_df = get_window_from_db(db_path=test_db, limit=5)
            self.assertIsNotNone(win_df)
            self.assertEqual(len(win_df), 5)
            self.assertIn("memory_psi_some_avg10", win_df.columns)
            self.assertAlmostEqual(float(win_df["memory_psi_some_avg10"].mean()), 1.75, places=4)

            feats = extract_features(win_df)
            self.assertIsNotNone(feats)
            self.assertEqual(list(feats.columns), FEATURE_COLUMNS)
            self.assertAlmostEqual(float(feats["psi_cpu_some"].iloc[0]), 3.25, places=4)
            self.assertAlmostEqual(float(feats["psi_mem_some"].iloc[0]), 1.75, places=4)
            self.assertAlmostEqual(float(feats["psi_io_some"].iloc[0]), 2.50, places=4)

            # Verify deterministic 7-class adapter on this DB window
            pred = predict_live_workload(db_path=test_db)
            self.assertTrue(pred["is_valid"])
            self.assertEqual(pred["workload"], "COMPILATION")
            self.assertEqual(set(pred["probabilities"].keys()), EXPECTED_CLASSES)
            self.assertAlmostEqual(sum(pred["probabilities"].values()), 1.0, places=2)

    def test_07_precompiled_vocab_regex_exact_parity(self):
        """Pre-compiled bucket and protected regexes match legacy token-by-token regexes identically."""
        def legacy_match(proc_name: str):
            if not proc_name or not isinstance(proc_name, str):
                return None
            name_lower = os.path.basename(proc_name.strip().lower())
            for bucket, tokens in WORKLOAD_BUCKETS.items():
                for token in tokens:
                    if re.search(rf"(^|[^a-z0-9]){re.escape(token)}([^a-z0-9]|$)", name_lower):
                        return bucket
            return None

        def legacy_protected(proc_name: str) -> bool:
            if not proc_name or not isinstance(proc_name, str):
                return True
            raw_lower = proc_name.strip().lower()
            if raw_lower.startswith("kworker") or raw_lower.startswith("rcu") or raw_lower.startswith("mt76"):
                return True
            name_lower = os.path.basename(raw_lower)
            if name_lower.startswith("kworker") or name_lower.startswith("rcu") or name_lower.startswith("mt76"):
                return True
            for prot in PROTECTED_NAMES:
                if re.search(rf"(^|[^a-z0-9]){re.escape(prot)}([^a-z0-9]|$)", name_lower):
                    return True
            return False

        samples = [
            "", None, "gcc", "/usr/bin/g++", "clang++-18", "cc1plus", "google-chrome-stable",
            "bash", "as", "go", "gopls", "ffmpeg", "/usr/local/bin/ffmpeg", "handbrake",
            "zoom", "discord", "steam", "hl2_linux", "systemd-journald", "kworker/u16:2",
            "rcu_preempt", "Xorg", "pipewire", "random_daemon_xyz", "my_custom_app",
        ]
        for bucket_tokens in WORKLOAD_BUCKETS.values():
            samples.extend(bucket_tokens)
        samples.extend(PROTECTED_NAMES)

        for name in samples:
            self.assertEqual(match_process_to_bucket(name), legacy_match(name), msg=f"Bucket mismatch on {name!r}")
            self.assertEqual(is_protected_process(name), legacy_protected(name), msg=f"Protected mismatch on {name!r}")

    def test_08_zero_ml_imports_and_os_doctor_workload_events_contract(self):
        """FocusOS runs without importing xgboost/sklearn, preserves all 14 workload_events columns, and feeds 0-100 confidence to OS Doctor."""
        # 1. Clean-interpreter verification that xgboost and sklearn are NOT loaded
        check_code = (
            "import sys; "
            "from focusos.rules.rule_engine import evaluate; "
            "from focusos.state_manager import WorkloadStateManager; "
            "from focusos.models.classifier import predict_live_workload, WorkloadPredictor; "
            "res = predict_live_workload(); "
            "assert 'xgboost' not in sys.modules, f'xgboost loaded: {list(sys.modules)}'; "
            "assert 'sklearn' not in sys.modules, f'sklearn loaded: {list(sys.modules)}'; "
            "print('CLEAN_NO_ML')"
        )
        proc = subprocess.run(
            [sys.executable, "-c", check_code],
            cwd=os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
            capture_output=True,
            text=True,
            check=True,
        )
        self.assertIn("CLEAN_NO_ML", proc.stdout)

        # 2. Verify WorkloadPredictor 7-class deterministic contract
        sample_row = {col: 0.0 for col in FEATURE_COLUMNS}
        sample_row.update({"cpu_mean": 72.0, "cpu_max": 88.0, "compiler_active": 1})
        pred_single = WorkloadPredictor().predict(pd.DataFrame([sample_row]))
        self.assertEqual(pred_single["workload"], "compilation")
        self.assertEqual(set(pred_single["probabilities"].keys()), EXPECTED_CLASSES)
        self.assertTrue(0.0 <= pred_single["confidence"] <= 100.0)

        # 3. Verify 14-column workload_events persistence and OS Doctor 0-100 confidence contract
        with tempfile.TemporaryDirectory() as tmpdir:
            temp_db = os.path.join(tmpdir, "telemetry.db")
            conn = db.create_connection(temp_db)
            db.init_workload_events_table(conn)

            procs = [
                {"pid": 801, "name": "gcc", "cpu_percent": 65.0, "memory_rss_mb": 300.0},
                {"pid": 802, "name": "cc1plus", "cpu_percent": 25.0, "memory_rss_mb": 250.0},
            ]
            sys_m = {"cpu_usage_percent": 90.0, "memory_used": 8000.0, "core_count": 8}
            scores = evaluate(procs, sys_m, bucket_history=deque(maxlen=8))
            sm = WorkloadStateManager(persistence_count=1)
            state = sm.update(scores, sys_m)

            self.assertTrue(0.0 < state["confidence"] <= 100.0)
            db.write_workload_event(
                conn,
                time.time(),
                state["workload"],
                state["state"],
                state["cpu_attribution"],
                state["ram_attribution"],
                state["score"],
                sys_m["cpu_usage_percent"],
                sys_m["memory_used"],
                state["top_process"],
                json.dumps(state["evidence"]),
                state["consecutive_cycles"],
                state["confidence"],
                state["workload"],
                json.dumps(state["ml_probabilities"]),
            )

            cols = [r[1] for r in conn.execute("PRAGMA table_info(workload_events)").fetchall()]
            expected_cols = [
                "id", "timestamp", "workload", "state", "cpu_attribution",
                "ram_attribution", "workload_score", "system_cpu", "system_memory",
                "top_process", "evidence_json", "persistence",
                "ml_confidence", "ml_workload", "ml_probabilities",
            ]
            self.assertEqual(cols, expected_cols)
            conn.close()

            with patch("os_doctor.i_forest_predict.DB_PATH", temp_db):
                wid, conf_pct = _get_default_workload_id()
            self.assertEqual(wid, 2)  # COMPILATION maps to baseline 2 (coding/build)
            self.assertGreater(conf_pct, 10.0)
            self.assertLessEqual(conf_pct, 100.0)

            # Verify rule_diagnosis.compute_confidence receives 0-100 scale without 100x underflow
            diag_conf = compute_confidence(top_deviation=4.0, focusos_confidence=conf_pct)
            self.assertAlmostEqual(diag_conf["focusos_component"], round(conf_pct, 1), places=1)
            self.assertGreater(diag_conf["combined"], 50.0)

            # Verify _parse_workload_input normalizes both 0..1 legacy tuples and 0..100 tuples
            self.assertEqual(_parse_workload_input((3, 0.92)), (3, 92.0))
            self.assertEqual(_parse_workload_input((1, 84.5)), (1, 84.5))


if __name__ == "__main__":
    unittest.main()
