import json
import os
import subprocess
import tempfile
import unittest
from unittest.mock import patch

import config
from focusos import cgroup_actuator as act

UID = os.getuid()
CG = f"/user.slice/user-{UID}.slice/user@{UID}.service/app.slice/hogtest.scope"


class FakeSystemctl:
    """Records calls and mimics `systemctl --user` for one unit."""

    def __init__(self, applied_weight="20", sysfs_weight="20", set_rc=0, loaded=True):
        self.calls = []
        self.weight = "100"
        self.memory_high = "infinity"
        self.mem_rc = 0
        self.applied_weight, self.sysfs_weight, self.set_rc, self.loaded = applied_weight, sysfs_weight, set_rc, loaded

    def __call__(self, *args):
        self.calls.append(args)
        if args[0] == "set-property":
            if args[3].startswith("MemoryHigh="):
                if self.mem_rc == 0:
                    self.memory_high = args[3].split("=", 1)[1]
                return subprocess.CompletedProcess(args, self.mem_rc, "", "")
            if self.set_rc == 0:
                self.weight = self.applied_weight
            return subprocess.CompletedProcess(args, self.set_rc, "", "")
        if args[0] == "revert":
            self.weight = "100"
            self.memory_high = "infinity"
            return subprocess.CompletedProcess(args, 0, "", "")
        if args[0] == "show":
            prop = args[2]
            value = {"CPUWeight": self.weight, "MemoryHigh": self.memory_high, "ControlGroup": CG, "LoadState": "loaded" if self.loaded else "not-found"}[prop]
            return subprocess.CompletedProcess(args, 0, value + "\n", "")
        raise AssertionError(args)


class CgroupActuatorTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.state = os.path.join(self.tmp.name, "state", "throttled.json")
        patcher = patch.object(config, "FOCUS_THROTTLE_STATE_PATH", self.state, create=True)
        patcher.start()
        self.addCleanup(patcher.stop)
        self.addCleanup(self.tmp.cleanup)

    def _run(self, fake, sysfs=None):
        sysfs_value = fake.sysfs_weight if sysfs is None else sysfs
        return (
            patch.object(act, "_systemctl", fake),
            patch.object(act, "_sysfs_weight", lambda _cg: sysfs_value),
        )

    def test_01_unit_for_cgroup_accepts_only_this_users_app_units(self):
        self.assertEqual(act.unit_for_cgroup(CG), "hogtest.scope")
        self.assertIsNone(act.unit_for_cgroup("/system.slice/ssh.service"))
        self.assertIsNone(act.unit_for_cgroup(f"/user.slice/user-{UID}.slice/session-3.scope"))
        self.assertIsNone(act.unit_for_cgroup(f"/user.slice/user-{UID+1}.slice/user@{UID+1}.service/app.slice/x.scope"))
        self.assertIsNone(act.unit_for_cgroup(f"/user.slice/user-{UID}.slice/user@{UID}.service/app.slice"))
        self.assertIsNone(act.unit_for_cgroup(None))

    def test_02_throttle_succeeds_when_systemd_and_sysfs_agree(self):
        fake = FakeSystemctl()
        a, b = self._run(fake)
        with a, b:
            self.assertTrue(act.throttle("hogtest.scope"))
        self.assertIn("hogtest.scope", act.throttled_units())
        self.assertIn(("set-property", "--runtime", "hogtest.scope", "CPUWeight=20", "IOWeight=20"), fake.calls)

    def test_03_state_is_written_before_acting(self):
        seen = {}

        class Spy(FakeSystemctl):
            def __call__(inner, *args):
                if args[0] == "set-property":
                    seen["state"] = json.load(open(self.state))
                return super().__call__(*args)

        a, b = self._run(Spy())
        with a, b:
            act.throttle("hogtest.scope")
        self.assertIn("hogtest.scope", seen["state"])

    def test_04_readback_mismatch_fails_and_keeps_no_state(self):
        fake = FakeSystemctl(sysfs_weight="100")
        a, b = self._run(fake)
        with a, b:
            self.assertFalse(act.throttle("hogtest.scope"))
        self.assertEqual(act.throttled_units(), [])
        self.assertIn(("revert", "hogtest.scope"), fake.calls)

    def test_05_failed_set_property_fails(self):
        fake = FakeSystemctl(set_rc=1)
        a, b = self._run(fake)
        with a, b:
            self.assertFalse(act.throttle("hogtest.scope"))
        self.assertEqual(act.throttled_units(), [])

    def test_06_units_outside_user_manager_or_protected_are_refused(self):
        fake = FakeSystemctl()
        a, b = self._run(fake)
        with a, b:
            self.assertFalse(act.throttle("session-3.scope"))
            self.assertFalse(act.throttle("hogtest.scope", protected={"hogtest.scope"}))
            self.assertFalse(act.throttle("notaunit"))
        self.assertEqual(fake.calls, [])

    def test_07_restore_reverts_and_clears_state(self):
        fake = FakeSystemctl()
        a, b = self._run(fake)
        with a, b:
            act.throttle("hogtest.scope")
            self.assertTrue(act.restore("hogtest.scope"))
        self.assertEqual(act.throttled_units(), [])
        self.assertEqual(fake.weight, "100")

    def test_08_crash_recovery_reverts_units_from_leftover_state(self):
        os.makedirs(os.path.dirname(self.state))
        with open(self.state, "w") as fh:
            json.dump({"hogtest.scope": {"cpu_weight": 20}, "gone.scope": {"cpu_weight": 20}}, fh)
        fake = FakeSystemctl()
        fake.weight = "20"
        a, b = self._run(fake)
        with a, b:
            reverted = act.restore_all_on_startup()
        self.assertIn("hogtest.scope", reverted)
        self.assertEqual(fake.weight, "100")

    def test_09_missing_unit_is_dropped_from_state(self):
        os.makedirs(os.path.dirname(self.state))
        with open(self.state, "w") as fh:
            json.dump({"gone.scope": {}}, fh)
        fake = FakeSystemctl(loaded=False)
        a, b = self._run(fake)
        with a, b:
            act.restore_all_on_startup()
        self.assertEqual(act.throttled_units(), [])


    def test_10_memory_cap_is_applied_after_weights_and_reverted(self):
        fake = FakeSystemctl()
        a, b = self._run(fake)
        with a, b:
            self.assertTrue(act.throttle("hogtest.scope", memory_high=2 * 1024**3))
            self.assertEqual(fake.memory_high, str(2 * 1024**3))
            self.assertEqual(json.load(open(self.state))["hogtest.scope"]["memory_high"], 2 * 1024**3)
            self.assertTrue(act.restore("hogtest.scope"))
        self.assertEqual(fake.memory_high, "infinity")
        self.assertEqual(act.throttled_units(), [])

    def test_11_memory_cap_refused_still_keeps_cpu_relief(self):
        fake = FakeSystemctl()
        fake.mem_rc = 1  # memory controller not delegated to the user manager
        a, b = self._run(fake)
        with a, b:
            self.assertTrue(act.throttle("hogtest.scope", memory_high=2 * 1024**3))
        self.assertEqual(fake.memory_high, "infinity")
        self.assertIn("hogtest.scope", act.throttled_units())


if __name__ == "__main__":
    unittest.main()
