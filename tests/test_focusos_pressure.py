import unittest

from focusos.pressure import CALM, STRESSED, PressureDetector


def _det(**kw):
    cgroups = {1: "/user.slice/term-a.scope", 2: "/user.slice/term-a.scope", 3: "/user.slice/ide.scope"}
    return PressureDetector(
        psi_on=25, psi_off=10, on_sec=10, off_sec=30, min_cpu_pct=50,
        cgroup_of=lambda pid: cgroups.get(pid), is_mine=lambda pid: pid != 99, **kw,
    )


PROCS = [{"pid": 1, "cpu_percent": 90.0}, {"pid": 2, "cpu_percent": 80.0}, {"pid": 3, "cpu_percent": 5.0}, {"pid": 99, "cpu_percent": 400.0}]


def _run(det, start, seconds, psi, procs=PROCS):
    events = []
    for t in range(start, start + seconds):
        ev = det.update(float(t), psi, procs)
        if ev:
            events.append((t, ev[0]))
    return events


class PressureDetectorTests(unittest.TestCase):
    def test_01_enters_stressed_only_after_on_sec(self):
        det = _det()
        self.assertEqual(_run(det, 0, 10, 40.0), [])  # 10 samples span 9 s
        self.assertEqual(det.state, CALM)
        self.assertEqual(_run(det, 10, 1, 40.0), [(10, "start")])
        self.assertEqual(det.state, STRESSED)

    def test_02_leaves_stressed_only_after_off_sec(self):
        det = _det()
        _run(det, 0, 11, 40.0)
        self.assertEqual(_run(det, 11, 30, 5.0), [])
        self.assertEqual(det.state, STRESSED)
        self.assertEqual(_run(det, 41, 1, 5.0), [(41, "end")])
        self.assertEqual(det.state, CALM)

    def test_03_flapping_input_never_triggers(self):
        det = _det()
        for t in range(0, 120):
            det.update(float(t), 60.0 if t % 5 else 0.0, PROCS)
        self.assertEqual(det.state, CALM)

    def test_04_between_thresholds_keeps_state(self):
        det = _det()
        _run(det, 0, 11, 40.0)
        _run(det, 11, 100, 15.0)  # above off threshold: stays stressed
        self.assertEqual(det.state, STRESSED)

    def test_05_brief_recovery_resets_the_off_timer(self):
        det = _det()
        _run(det, 0, 11, 40.0)
        _run(det, 11, 20, 5.0)
        _run(det, 31, 1, 30.0)
        self.assertEqual(_run(det, 32, 20, 5.0), [])
        self.assertEqual(det.state, STRESSED)

    def test_06_culprit_cgroup_sums_per_cgroup_and_skips_foreign_and_small(self):
        det = _det()
        events = []
        for t in range(0, 11):
            ev = det.update(float(t), 40.0, PROCS)
            if ev:
                events.append(ev)
        episode = events[0][1]
        self.assertEqual([c["cgroup"] for c in episode.culprits], ["/user.slice/term-a.scope"])
        self.assertAlmostEqual(episode.culprits[0]["cpu_pct"], 170.0)

    def test_07_peak_tracked_and_episode_returned_on_end(self):
        det = _det()
        _run(det, 0, 11, 40.0)
        det.update(11.0, 77.0, PROCS)
        events = [det.update(float(t), 1.0, PROCS) for t in range(12, 43)]
        end = [e for e in events if e][0]
        self.assertEqual(end[0], "end")
        self.assertEqual(end[1].peak_psi, 77.0)
        self.assertIsNotNone(end[1].end_ts)


if __name__ == "__main__":
    unittest.main()
