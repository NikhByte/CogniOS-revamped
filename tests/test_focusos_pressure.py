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



class IoPressureTests(unittest.TestCase):
    def _det(self):
        cgroups = {1: "/user.slice/term-a.scope", 2: "/user.slice/backup.scope"}
        return PressureDetector(
            psi_on=25, psi_off=10, on_sec=10, off_sec=30, min_cpu_pct=50,
            io_psi_on=30, io_psi_off=10, min_io_mb_s=20,
            cgroup_of=lambda pid: cgroups.get(pid), is_mine=lambda pid: True,
        )

    def test_01_io_pressure_alone_starts_an_episode_naming_the_disk_hog(self):
        det = self._det()
        procs = [{"pid": 1, "cpu_percent": 5.0}, {"pid": 2, "cpu_percent": 3.0}]
        events = []
        for t in range(0, 11):
            ev = det.update(float(t), 2.0, procs, io_psi=45.0, io_by_cgroup={"/user.slice/backup.scope": 80.0})
            if ev:
                events.append(ev)
        self.assertEqual(len(events), 1)
        kind, episode = events[0]
        self.assertEqual(kind, "start")
        self.assertEqual(episode.trigger, "io")
        self.assertEqual([c["cgroup"] for c in episode.culprits], ["/user.slice/backup.scope"])
        self.assertEqual(episode.culprits[0]["io_mb_s"], 80.0)

    def test_02_stays_stressed_while_either_pressure_is_high(self):
        det = self._det()
        for t in range(0, 11):
            det.update(float(t), 40.0, [], io_psi=0.0)
        self.assertEqual(det.state, STRESSED)
        for t in range(11, 60):
            self.assertIsNone(det.update(float(t), 2.0, [], io_psi=20.0))  # CPU calm, disk still busy
        self.assertEqual(det.state, STRESSED)
        ended = [det.update(float(t), 2.0, [], io_psi=2.0) for t in range(60, 91)]
        self.assertEqual(ended[-1][0], "end")

    def test_03_io_is_watched_only_when_needed(self):
        det = self._det()
        self.assertFalse(det.io_watch_needed(3.0))
        self.assertTrue(det.io_watch_needed(12.0))


class MemoryPressureTests(unittest.TestCase):
    def _det(self):
        return PressureDetector(
            psi_on=25, psi_off=10, on_sec=10, off_sec=30, min_cpu_pct=50,
            io_psi_on=30, io_psi_off=10, min_io_mb_s=20,
            mem_psi_on=20, mem_psi_off=5, min_mem_mb=1024,
            cgroup_of=lambda pid: None, is_mine=lambda pid: True,
        )

    def test_01_memory_pressure_starts_an_episode_naming_the_memory_hog(self):
        det = self._det()
        mem = {"/user.slice/browser.scope": 6000.0, "/user.slice/editor.scope": 300.0}
        events = [det.update(float(t), 2.0, [], io_psi=1.0, mem_psi=35.0, mem_by_cgroup=mem) for t in range(0, 11)]
        kind, episode = [e for e in events if e][0]
        self.assertEqual(kind, "start")
        self.assertEqual(episode.trigger, "mem")
        self.assertEqual([c["cgroup"] for c in episode.culprits], ["/user.slice/browser.scope"])
        self.assertEqual(episode.culprits[0]["mem_mb"], 6000.0)

    def test_02_big_but_calm_memory_is_never_a_culprit(self):
        det = self._det()
        for t in range(0, 11):
            det.update(float(t), 40.0, [], mem_psi=0.0)  # CPU stress, memory fine: no samples
        self.assertEqual(det.state, STRESSED)
        self.assertEqual(det.culprits(11.0), [])

    def test_03_stays_stressed_until_memory_calms_down(self):
        det = self._det()
        for t in range(0, 11):
            det.update(float(t), 2.0, [], mem_psi=30.0, mem_by_cgroup={})
        self.assertEqual(det.state, STRESSED)
        for t in range(11, 60):
            self.assertIsNone(det.update(float(t), 2.0, [], mem_psi=8.0, mem_by_cgroup={}))
        ended = [det.update(float(t), 2.0, [], mem_psi=1.0) for t in range(60, 91)]
        self.assertEqual(ended[-1][0], "end")

    def test_04_memory_is_watched_only_when_needed(self):
        det = self._det()
        self.assertFalse(det.mem_watch_needed(1.0))
        self.assertTrue(det.mem_watch_needed(6.0))


class CgroupMemMeterTests(unittest.TestCase):
    def test_01_reads_memory_current_with_rss_fallback(self):
        import os
        import tempfile

        from focusos.mem_usage import CgroupMemMeter

        with tempfile.TemporaryDirectory() as root:
            proc, sysfs = os.path.join(root, "proc"), os.path.join(root, "sys")
            for pid, pages in (("11", 1000), ("12", 2000), ("13", 500)):
                os.makedirs(os.path.join(proc, pid))
                with open(os.path.join(proc, pid, "statm"), "w") as fh:
                    fh.write(f"9999 {pages} 0 0 0 0 0\n")
            os.makedirs(os.path.join(sysfs, "user.slice", "a.scope"))
            with open(os.path.join(sysfs, "user.slice", "a.scope", "memory.current"), "w") as fh:
                fh.write(str(512 * 1024 * 1024))
            cgroups = {11: "/user.slice/a.scope", 12: "/user.slice/a.scope", 13: "/user.slice/b.scope"}
            meter = CgroupMemMeter(proc, sysfs, cgroup_of=lambda pid: cgroups.get(pid), is_mine=lambda pid: True)
            out = meter.sample()
            self.assertEqual(out["/user.slice/a.scope"], 512.0)
            page = os.sysconf("SC_PAGE_SIZE")
            self.assertAlmostEqual(out["/user.slice/b.scope"], 500 * page / (1024 * 1024))
            self.assertIsNone(meter.current_bytes("/user.slice/missing.scope"))


class CgroupIoMeterTests(unittest.TestCase):
    def test_01_rates_are_summed_per_cgroup(self):
        import os
        import tempfile

        from focusos.io_usage import CgroupIoMeter

        with tempfile.TemporaryDirectory() as root:
            def write(pid, rb, wb):
                os.makedirs(f"{root}/{pid}", exist_ok=True)
                with open(f"{root}/{pid}/io", "w") as fh:
                    fh.write(f"rchar: 1\nread_bytes: {rb}\nwrite_bytes: {wb}\n")

            cg = {10: "/a.scope", 11: "/a.scope", 12: "/b.scope"}
            meter = CgroupIoMeter(proc_root=root, cgroup_of=cg.get, is_mine=lambda pid: True)
            for pid in cg:
                write(pid, 0, 0)
            self.assertEqual(meter.sample(0.0), {})
            mb = 1024 * 1024
            write(10, 10 * mb, 0)
            write(11, 0, 10 * mb)
            write(12, 4 * mb, 0)
            rates = meter.sample(2.0)
            self.assertAlmostEqual(rates["/a.scope"], 10.0)
            self.assertAlmostEqual(rates["/b.scope"], 2.0)


if __name__ == "__main__":
    unittest.main()
