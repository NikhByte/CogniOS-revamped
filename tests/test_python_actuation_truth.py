"""Truthfulness checks for the Python scheduling fallback."""

import unittest
from unittest.mock import patch

from focusos import optimisation


class _Process:
    def __init__(self, pid=901, nice=0, ignore_writes=False):
        self.pid = pid
        self.info = {"pid": pid, "name": "compiler"}
        self._nice = nice
        self.ignore_writes = ignore_writes

    def nice(self, value=None):
        if value is not None and not self.ignore_writes:
            self._nice = value
        return self._nice

    def create_time(self):
        return 1.0


class PythonActuationTruthTests(unittest.TestCase):
    def test_mode_precedence_and_advisory_fallback(self):
        with patch.object(optimisation, "_has_cap_sys_nice", return_value=True), \
             patch.object(optimisation, "_has_systemd_user_cgroup_v2", return_value=True):
            self.assertEqual(optimisation.get_actuation_mode(), optimisation.ACTUATION_CAP_SYS_NICE)
        with patch.object(optimisation, "_has_cap_sys_nice", return_value=False), \
             patch.object(optimisation, "_has_systemd_user_cgroup_v2", return_value=True):
            self.assertEqual(
                optimisation.get_actuation_mode(),
                optimisation.ACTUATION_CGROUP_V2_SYSTEMD_USER,
            )
        with patch.object(optimisation, "_has_cap_sys_nice", return_value=False), \
             patch.object(optimisation, "_has_systemd_user_cgroup_v2", return_value=False):
            self.assertEqual(optimisation.get_actuation_mode(), optimisation.ACTUATION_ADVISORY_ONLY)

    def test_live_unprivileged_fallback_is_advisory_and_never_persisted(self):
        with patch.object(optimisation, "_can_use_rust_actuation", return_value=False), \
             patch.object(optimisation, "_is_live_psutil_process_iter", return_value=True), \
             patch.object(optimisation, "get_actuation_mode", return_value=optimisation.ACTUATION_ADVISORY_ONLY), \
             patch.object(optimisation.db, "write_optimization_events_batch") as write_batch:
            actions = optimisation.apply_policy(
                {"workload": "CODING", "target_bucket_nice": -5},
                {"target_pids": [901]},
                conn=object(),
            )
        self.assertEqual(actions[0]["action"], "advisory_only")
        self.assertFalse(actions[0]["success"])
        write_batch.assert_not_called()

    def test_noop_and_failed_readback_never_become_success_events(self):
        for proc in (_Process(nice=5), _Process(nice=0, ignore_writes=True)):
            with self.subTest(initial=proc.nice(), ignored=proc.ignore_writes), \
                 patch.object(optimisation, "_can_use_rust_actuation", return_value=False), \
                 patch.object(optimisation, "get_actuation_mode", return_value=optimisation.ACTUATION_CAP_SYS_NICE), \
                 patch.object(optimisation.psutil, "process_iter", return_value=[proc]), \
                 patch.object(optimisation, "is_protected", return_value=False), \
                 patch.object(optimisation, "_save_original_deferred"), \
                 patch.object(optimisation.db, "write_optimization_events_batch") as write_batch:
                actions = optimisation.apply_policy(
                    {"workload": "CODING", "target_bucket_nice": 5, "background_nice": 0},
                    {"target_pids": [proc.pid]},
                    conn=object(),
                )
            self.assertEqual(actions[0]["action"], "actuation_unverified")
            self.assertFalse(actions[0]["success"])
            write_batch.assert_not_called()

    def test_rust_contract_requires_applied_and_verified(self):
        class _Kernel:
            def __init__(self, record):
                self.record = record

            def apply_policy_batch_rs(self, *_args):
                return [dict(self.record)], []

        base = {
            "pid": 902, "process_name": "compiler", "workload": "CODING",
            "action": "nice -> 5", "old_value": "0", "new_value": "5",
            "reason": "test",
        }
        for truth, should_write in (
            ({"success": True, "applied": True, "verified": True, "status": "verified"}, True),
            ({"success": False, "applied": False, "verified": False, "status": "failed"}, False),
        ):
            record = {**base, **truth}
            with self.subTest(truth=truth), \
                 patch.object(optimisation, "_can_use_rust_actuation", return_value=True), \
                 patch.object(optimisation, "get_rust_kernel", return_value=_Kernel(record)), \
                 patch.object(optimisation, "get_actuation_mode", return_value=optimisation.ACTUATION_CGROUP_V2_SYSTEMD_USER), \
                 patch.object(optimisation, "_ensure_loaded", return_value=":memory:"), \
                 patch.object(optimisation.db, "write_optimization_events_batch") as write_batch:
                actions = optimisation.apply_policy(
                    {"workload": "CODING", "target_bucket_nice": 5},
                    {"target_pids": [902]},
                    conn=object(),
                )
            self.assertEqual(write_batch.called, should_write)
            if should_write:
                self.assertEqual(actions[0]["status"], "verified")
            else:
                self.assertEqual(actions[0]["action"], "advisory_only")
                self.assertEqual(actions[0]["actuation_mode"], optimisation.ACTUATION_ADVISORY_ONLY)


if __name__ == "__main__":
    unittest.main()
