import os
import subprocess
import tempfile
import unittest

from focusos import selfcheck as sc


def _res(rc=0, out="", err=""):
    return subprocess.CompletedProcess([], rc, out, err)


class SelfCheckTests(unittest.TestCase):
    def test_01_delegated_controllers_read_from_user_manager_cgroup(self):
        with tempfile.TemporaryDirectory() as root:
            d = os.path.join(root, "user.slice", "user-1000.slice", "user@1000.service")
            os.makedirs(d)
            with open(os.path.join(d, "cgroup.controllers"), "w") as fh:
                fh.write("cpu memory pids\n")
            self.assertEqual(sc.delegated_controllers(1000, root), {"cpu", "memory", "pids"})
            self.assertIsNone(sc.delegated_controllers(1001, root))

    def test_02_missing_cpu_fails_missing_io_or_memory_only_warns(self):
        statuses = {label: s for s, label, _d in sc.check_delegation({"cpu", "pids"})}
        self.assertEqual(statuses, {"CPU weight": sc.OK, "disk (IO) weight": sc.WARN, "memory cap": sc.WARN})
        self.assertEqual(sc.check_delegation({"io", "memory"})[0][0], sc.FAIL)
        self.assertEqual(sc.check_delegation(None)[0][0], sc.FAIL)

    def test_03_leftover_throttles_warn_only_without_a_running_daemon(self):
        self.assertEqual(sc.check_leftovers(False, units=[])[0], sc.OK)
        self.assertEqual(sc.check_leftovers(True, units=["hog.scope"])[0], sc.OK)
        status, _label, detail = sc.check_leftovers(False, units=["hog.scope"])
        self.assertEqual(status, sc.WARN)
        self.assertIn("--restore-all", detail)

    def test_04_service_and_user_manager(self):
        self.assertEqual(sc.check_service(lambda *a: _res(0, "active\n"))[0], sc.OK)
        self.assertEqual(sc.check_service(lambda *a: _res(3, "inactive\n"))[0], sc.WARN)
        self.assertEqual(sc.check_user_manager(lambda *a: None)[0], sc.FAIL)
        self.assertEqual(sc.check_user_manager(lambda *a: _res(0))[0], sc.OK)

    def test_05_focus_extension(self):
        class Fake:
            def __init__(self, available, hit):
                self.available, self._hit = available, hit

            def focused(self):
                return self._hit

        status, _l, detail = sc.check_focus_extension(Fake(True, (42, "firefox")))
        self.assertEqual(status, sc.OK)
        self.assertIn("firefox", detail)
        self.assertEqual(sc.check_focus_extension(Fake(False, None))[0], sc.WARN)

    def test_06_live_try_throttles_caps_restores_and_always_stops_the_unit(self):
        calls, shown = [], {}

        def run(*cmd):
            calls.append(cmd)
            return _res(0)

        def throttle(unit, memory_high=None):
            shown["MemoryHigh"] = str(memory_high)
            return True

        out = sc.try_throttle(run=run, throttle=throttle, restore=lambda u: True,
                              show=lambda u, p: shown.get(p), sleep=lambda s: None)
        self.assertEqual([s for s, _l, _d in out], [sc.OK, sc.OK, sc.OK])
        self.assertEqual(calls[0][0], "systemd-run")
        self.assertEqual(calls[-1][:3], ("systemctl", "--user", "stop"))

    def test_07_live_try_reports_a_refused_throttle_and_still_stops(self):
        calls = []

        def run(*cmd):
            calls.append(cmd)
            return _res(0)

        out = sc.try_throttle(run=run, throttle=lambda u, memory_high=None: False, restore=lambda u: True,
                              show=lambda u, p: None, sleep=lambda s: None)
        self.assertEqual(out[0][0], sc.FAIL)
        self.assertEqual(calls[-1][:3], ("systemctl", "--user", "stop"))
        failed = sc.try_throttle(run=lambda *c: _res(1, err="Failed to connect to bus"), sleep=lambda s: None)
        self.assertEqual(failed[0][0], sc.FAIL)
        self.assertIn("Failed to connect", failed[0][2])


if __name__ == "__main__":
    unittest.main()
