"""OS Doctor: no alerts for harmless drops, one row per incident, graded scores, grouped CPU culprit."""

import json
import os
import sqlite3
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

import config
from dashboard.sqlite_queries import gauge_score
from os_doctor import alerts_db, culprit, detector
from os_doctor.detector import Detector, HostBaseline, flag_anomaly, learned_score
from os_doctor.explain import explain
from os_doctor.featuring import ML_FEATURES

IDX = {name: i for i, name in enumerate(ML_FEATURES)}


def _vec(rng, **overrides):
    v = np.zeros(len(ML_FEATURES))
    v[IDX["cpu_usage_percent"]] = 20.0 + rng.normal(0, 1.0)
    v[IDX["memory_percent"]] = 40.0 + rng.normal(0, 0.5)
    v[IDX["cpu_psi_some_avg10"]] = 3.0 + rng.normal(0, 1.0)  # this host always has a little CPU pressure
    for name, val in overrides.items():
        v[IDX[name]] = val
    return v


def _trained(samples=60):
    rng = np.random.default_rng(7)
    det = Detector(baseline=HostBaseline(capacity=200, min_samples=samples))
    for _ in range(samples):
        assert det.check(_vec(rng)) is None
    return det, rng


class HarmlessDropTests(unittest.TestCase):
    def test_falling_gradients_never_alert(self):
        det, rng = _trained()
        for feature in ("thread_count_gradient", "memory_percent_gradient", "open_fds_gradient"):
            for _ in range(5):
                self.assertIsNone(det.check(_vec(rng, **{feature: -50.0, "cpu_psi_some_avg10": 4.5})), feature)

    def test_rising_gradient_with_pressure_still_alerts(self):
        det, rng = _trained()
        results = [det.check(_vec(rng, thread_count_gradient=50.0, cpu_psi_some_avg10=4.5)) for _ in range(3)]
        self.assertIsNotNone(results[2])
        top = results[2]["learned_deviations"][0]
        self.assertEqual(top["feature"], "thread_count_gradient")
        self.assertGreater(top["z"], 0)
        self.assertNotEqual(explain(results[2], {})["issue"], "Unclassified anomaly")


class ScoreTests(unittest.TestCase):
    def test_learned_score_grows_with_how_far_over_the_threshold(self):
        self.assertEqual(learned_score(6.0, 6.0), -0.15)
        self.assertEqual(learned_score(60.0, 6.0), -0.25)
        self.assertEqual(learned_score(600.0, 6.0), -0.35)
        self.assertEqual(learned_score(6000.0, 6.0), -0.35)

    def test_gauge_spreads_scores_instead_of_always_99(self):
        self.assertEqual(gauge_score(-0.15), 50)
        self.assertEqual(gauge_score(-0.25), 74)
        self.assertEqual(gauge_score(-0.35), 99)
        self.assertEqual(gauge_score(-0.05), 27)
        self.assertEqual(gauge_score(-0.0), 15)


class IncidentTests(unittest.TestCase):
    def _run(self, frames, gap=60):
        written, refreshed = [], []
        frames = list(frames)
        ticks = {"n": 0}

        def provider():
            i = min(ticks["n"], len(frames) - 1)
            ticks["n"] += 1
            return frames[i], None, {"sys_id": ticks["n"], "timestamp": str(ticks["n"])}

        def writer(payload, metadata):
            written.append(payload)
            return len(written)

        with patch.object(config, "OS_DOCTOR_INCIDENT_GAP_SEC", gap):
            flag_anomaly(
                payload_provider=provider,
                max_ticks=len(frames),
                poll_interval=0,
                alert_writer=writer,
                alert_refresher=lambda row_id, payload, metadata: refreshed.append((row_id, payload)),
                detector=Detector(baseline=HostBaseline(capacity=50, min_samples=40)),
                state_path="",
            )
        return written, refreshed

    def test_same_incident_is_one_row_refreshed_in_place(self):
        rng = np.random.default_rng(3)
        mem = dict(zip(ML_FEATURES, _vec(rng, memory_psi_full_avg10=10.0)))
        written, refreshed = self._run([mem] * 5)
        self.assertEqual(len(written), 1)
        self.assertEqual(len(refreshed), 4)
        self.assertTrue(all(row_id == 1 for row_id, _ in refreshed))
        self.assertEqual(refreshed[-1][1]["repeats"], 5)
        self.assertEqual(refreshed[-1][1]["first_seen"], written[0]["first_seen"])

    def test_a_different_trigger_or_a_long_gap_starts_a_new_row(self):
        rng = np.random.default_rng(4)
        mem = dict(zip(ML_FEATURES, _vec(rng, memory_psi_full_avg10=10.0)))
        written, _ = self._run([mem] * 3, gap=-1)
        self.assertEqual(len(written), 3)

    def test_refresh_updates_the_row_and_keeps_one_row(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "alerts.db")
            with patch.object(alerts_db, "ALERTS_DB_PATH", path):
                row_id = alerts_db.write_to_alerts_table({"anomaly_score": -0.15}, {"a": 1})
                alerts_db.refresh_alert_row(row_id, {"anomaly_score": -0.3, "repeats": 2}, {"a": 2})
            conn = sqlite3.connect(path)
            rows = conn.execute("SELECT id, data, metadata FROM alerts").fetchall()
            conn.close()
        self.assertEqual(len(rows), 1)
        self.assertEqual(json.loads(rows[0][1])["repeats"], 2)
        self.assertEqual(json.loads(rows[0][2]), {"a": 2})


class CpuCulpritTests(unittest.TestCase):
    @staticmethod
    def _write(root, pid, comm, ticks):
        os.makedirs(os.path.join(root, str(pid)), exist_ok=True)
        with open(os.path.join(root, str(pid), "comm"), "w") as fh:
            fh.write(comm + "\n")
        with open(os.path.join(root, str(pid), "stat"), "w") as fh:
            fh.write(f"{pid} ({comm}) R 1 1 1 0 -1 0 0 0 0 0 {ticks} 0 0 0 20 0 1 0 0\n")

    def test_many_copies_of_one_job_beat_one_busy_app(self):
        clk = os.sysconf("SC_CLK_TCK")
        with tempfile.TemporaryDirectory() as root:
            for i in range(16):
                self._write(root, 1000 + i, "sha256sum", 0)
            self._write(root, 50, "findling-app", 0)

            def advance(_sec):
                for i in range(16):
                    self._write(root, 1000 + i, "sha256sum", clk)  # 100% of a core each
                self._write(root, 50, "findling-app", int(1.5 * clk))  # 150%

            with patch.object(culprit.time, "sleep", side_effect=advance):
                top = culprit.sample_top_cpu_group(window_sec=1.0, proc_root=root)
        self.assertEqual(top["name"], "sha256sum")
        self.assertEqual(top["count"], 16)
        self.assertAlmostEqual(top["value"], 1600.0, delta=1.0)

    def test_cpu_alert_names_the_group(self):
        payload = {"guardrails": [{"feature": "cpu_psi_some_avg10", "comparator": ">="}],
                   "culprit": {"pid": 1000, "name": "sha256sum", "value": 1600.0, "count": 16}}
        text = explain(payload, {"cpu_1_name": "findling-app", "cpu_1_pid": 50})
        self.assertIn("sha256sum (16 processes)", text["cause"])
        self.assertNotIn("findling-app", text["cause"])

    def test_new_cpu_incident_samples_the_culprit_once(self):
        calls = []

        def fake(window_sec=1.0):
            calls.append(window_sec)
            return {"pid": 1, "name": "job", "value": 400.0, "count": 4}

        alert = {"guardrails": [{"feature": "cpu_psi_some_avg10", "comparator": ">="}]}
        with patch.object(detector, "sample_top_cpu_group", side_effect=fake):
            inc = detector._record_alert(dict(alert), {}, None, 60, lambda p, m: 9, lambda *a: None)
            again = dict(alert)
            detector._record_alert(again, {}, inc, 60, lambda p, m: 9, lambda *a: None)
        self.assertEqual(len(calls), 1)
        self.assertEqual(again["culprit"]["name"], "job")


if __name__ == "__main__":
    unittest.main()
