import subprocess
import unittest

from focusos.focused_app import FocusedApp, parse_reply


def _done(code=0, out=""):
    return subprocess.CompletedProcess([], code, out, "")


class Clock:
    def __init__(self):
        self.t = 0.0

    def __call__(self):
        return self.t


class FocusedAppTests(unittest.TestCase):
    def test_01_parse_reply(self):
        self.assertEqual(parse_reply("(uint32 4242, 'firefox')\n"), (4242, "firefox"))
        self.assertEqual(parse_reply("(uint32 7, '')"), (7, ""))
        self.assertIsNone(parse_reply("(uint32 0, '')"))
        self.assertIsNone(parse_reply("garbage"))

    def test_02_returns_the_focused_cgroup_and_caches_briefly(self):
        calls = []
        clock = Clock()

        def run(cmd, **_kw):
            calls.append(cmd)
            return _done(0, "(uint32 4242, 'firefox')")

        app = FocusedApp(run=run, cgroup_of={4242: "/app.slice/app-firefox.scope"}.get, clock=clock)
        self.assertEqual(app.cgroup(), "/app.slice/app-firefox.scope")
        self.assertEqual(app.cgroup(), "/app.slice/app-firefox.scope")
        self.assertEqual(len(calls), 1)
        self.assertTrue(app.available)
        clock.t = 5.0
        app.cgroup()
        self.assertEqual(len(calls), 2)

    def test_03_missing_extension_backs_off(self):
        calls = []
        clock = Clock()

        def run(cmd, **_kw):
            calls.append(cmd)
            return _done(1)

        app = FocusedApp(run=run, cgroup_of=lambda pid: "/x", clock=clock, retry_after_sec=60)
        self.assertIsNone(app.cgroup())
        clock.t = 30.0
        self.assertIsNone(app.cgroup())
        self.assertEqual(len(calls), 1)
        self.assertFalse(app.available)
        clock.t = 61.0
        app.cgroup()
        self.assertEqual(len(calls), 2)

    def test_04_gdbus_errors_are_not_fatal(self):
        def run(cmd, **_kw):
            raise subprocess.TimeoutExpired(cmd, 2)

        self.assertIsNone(FocusedApp(run=run, cgroup_of=lambda pid: "/x").cgroup())


if __name__ == "__main__":
    unittest.main()
