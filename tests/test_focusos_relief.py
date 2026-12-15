import unittest
from unittest.mock import patch

import config
from focusos.relief import ReliefController

HOG = "/user.slice/user-1000.slice/user@1000.service/app.slice/hog.scope"
APP = "/user.slice/user-1000.slice/user@1000.service/app.slice/app-firefox.scope"
OTHER = "/user.slice/user-1000.slice/user@1000.service/app.slice/build.scope"
SESSION = "/user.slice/user-1000.slice/session-3.scope"


def _unit_for(path):
    return path.rsplit("/", 1)[-1] if "user@1000.service" in path else None


def _ctl(comms=None, focused=None, mem_bytes=None):
    log = {"throttled": [], "restored": [], "actions": [], "psi_after": []}

    def throttle(unit, memory_high=None):
        log["throttled"].append(unit)
        if memory_high is not None:
            log.setdefault("caps", {})[unit] = memory_high
        return True

    def restore(unit):
        log["restored"].append(unit)
        return True

    def record(**kw):
        log["actions"].append(kw)
        return len(log["actions"])

    ctl = ReliefController(
        throttle=throttle, restore=restore, unit_for=_unit_for,
        comms_for=lambda path: (comms or {}).get(path, []),
        record=record, record_psi_after=lambda i, psi: log["psi_after"].append((i, psi)),
        focused_cgroup=lambda: focused[0] if focused else None,
        mem_bytes=lambda path: (mem_bytes or {}).get(path),
    )
    return ctl, log


def c(path, pct):
    return {"cgroup": path, "cpu_pct": pct}


class ReliefTests(unittest.TestCase):
    def test_01_throttles_hog_but_not_protected_or_non_user_units(self):
        ctl, log = _ctl(comms={HOG: ["sha256sum"], APP: ["firefox"]})
        ctl.on_stress_start(0.0, 60.0, [c(APP, 300), c(SESSION, 200), c(HOG, 150)])
        self.assertEqual(log["throttled"], ["hog.scope"])
        self.assertEqual(log["actions"][0]["action"], "throttle")
        self.assertEqual(log["actions"][0]["psi_at_action"], 60.0)

    def test_02_protect_matches_process_names_inside_the_unit(self):
        ctl, log = _ctl(comms={OTHER: ["rust-analyzer", "code"]})
        ctl.on_stress_start(0.0, 60.0, [c(OTHER, 400)])
        self.assertEqual(log["throttled"], [])

    def test_02b_protect_matches_whole_words_only(self):
        from focusos.relief import name_matches

        self.assertTrue(name_matches("obs", "obs"))
        self.assertTrue(name_matches("obs", "app-obs-1234.scope"))
        self.assertFalse(name_matches("obs", "jobs-runner"))
        self.assertFalse(name_matches("code", "decoder"))
        self.assertTrue(name_matches("firefox", "app-gnome-firefox-5531.scope"))
        self.assertTrue(name_matches("org.gnome.Terminal", "app-org.gnome.Terminal-77.scope"))
        # /proc/<pid>/comm is cut at 15 characters
        self.assertTrue(name_matches("gnome-terminal", "gnome-terminal-"))
        self.assertFalse(name_matches("", "anything"))

    def test_02c_lookalike_names_are_not_protected(self):
        ctl, log = _ctl(comms={HOG: ["jobs-runner", "decoder"]})
        ctl.on_stress_start(0.0, 60.0, [c(HOG, 150)])
        self.assertEqual(log["throttled"], ["hog.scope"])

    def test_02e_watch_mode_records_but_changes_nothing(self):
        ctl, log = _ctl()
        with patch.object(config, "FOCUS_MODE", "watch"):
            ctl.on_stress_start(0.0, 60.0, [c(HOG, 150)])
            ctl.restore_all(40.0, 5.0, "stress ended")
        self.assertEqual(log["throttled"], [])
        self.assertEqual(log["restored"], [])
        self.assertEqual([a["action"] for a in log["actions"]], ["would throttle", "would restore"])

    def test_02f_switching_to_watch_still_restores_real_throttles(self):
        ctl, log = _ctl()
        ctl.on_stress_start(0.0, 60.0, [c(HOG, 150)])
        with patch.object(config, "FOCUS_MODE", "watch"):
            ctl.restore_all(40.0, 5.0, "stress ended")
        self.assertEqual(log["throttled"], ["hog.scope"])
        self.assertEqual(log["restored"], ["hog.scope"])

    def test_02d_terminal_tab_running_a_build_is_protected_by_default(self):
        tab = "/user.slice/user-1000.slice/user@1000.service/app.slice/vte-spawn-1a2b.scope"
        ctl, log = _ctl(comms={tab: ["bash", "cargo", "rustc", "cc1plus"], HOG: ["sha256sum"]})
        ctl.on_stress_start(0.0, 60.0, [c(tab, 900), c(HOG, 800)])
        self.assertEqual(log["throttled"], ["hog.scope"])

    def test_02g_disk_hog_stays_throttled_while_it_keeps_writing(self):
        ctl, log = _ctl()
        disk = {"cgroup": HOG, "cpu_pct": 3.0, "io_mb_s": 80.0}
        ctl.on_stress_start(0.0, 40.0, [disk])
        for t in range(5, 61, 5):
            ctl.tick(float(t), 40.0, [disk])
        self.assertEqual(log["throttled"], ["hog.scope"])
        self.assertEqual(log["restored"], [])
        self.assertIn("disk 80.0 MB/s", log["actions"][0]["reason"])

    def test_02h_focused_app_is_never_throttled(self):
        ctl, log = _ctl(focused=[OTHER])
        ctl.on_stress_start(0.0, 60.0, [c(OTHER, 400), c(HOG, 150)])
        self.assertEqual(log["throttled"], ["hog.scope"])

    def test_02i_switching_to_a_throttled_app_restores_it(self):
        focused = [None]
        ctl, log = _ctl(focused=focused)
        ctl.on_stress_start(0.0, 60.0, [c(HOG, 150)])
        self.assertEqual(log["throttled"], ["hog.scope"])
        focused[0] = HOG
        ctl.tick(5.0, 60.0, [c(HOG, 150)])
        self.assertEqual(log["restored"], ["hog.scope"])
        self.assertEqual(log["actions"][-1]["reason"], "you switched to it")
        self.assertEqual(log["throttled"], ["hog.scope"])  # not throttled again while focused

    def test_02j_focus_protection_can_be_turned_off(self):
        ctl, log = _ctl(focused=[HOG])
        with patch.object(config, "FOCUS_PROTECT_FOCUSED", False):
            ctl.on_stress_start(0.0, 60.0, [c(HOG, 150)])
        self.assertEqual(log["throttled"], ["hog.scope"])

    def test_02k_memory_hog_is_capped_at_its_current_size(self):
        mb = 1024 * 1024
        ctl, log = _ctl(mem_bytes={HOG: 3000 * mb})
        ctl.on_stress_start(0.0, 30.0, [{"cgroup": HOG, "cpu_pct": 5.0, "io_mb_s": 0.0, "mem_mb": 2900.0}])
        self.assertEqual(log["throttled"], ["hog.scope"])
        self.assertEqual(log["caps"]["hog.scope"], int(3000 * mb * 1.05))
        self.assertIn("memory 2900 MB", log["actions"][0]["reason"])
        self.assertIn("capped at", log["actions"][0]["reason"])

    def test_02l_cpu_hog_gets_no_memory_cap_and_cap_can_be_turned_off(self):
        ctl, log = _ctl()
        ctl.on_stress_start(0.0, 60.0, [c(HOG, 150)])
        self.assertNotIn("caps", log)
        ctl, log = _ctl()
        with patch.object(config, "FOCUS_MEM_CAP", False):
            ctl.on_stress_start(0.0, 30.0, [{"cgroup": HOG, "cpu_pct": 5.0, "io_mb_s": 0.0, "mem_mb": 4000.0}])
        self.assertEqual(log["throttled"], ["hog.scope"])
        self.assertNotIn("caps", log)

    def test_02m_memory_hog_stays_capped_while_it_holds_memory(self):
        ctl, log = _ctl()
        hog = {"cgroup": HOG, "cpu_pct": 1.0, "io_mb_s": 0.0, "mem_mb": 3000.0}
        ctl.on_stress_start(0.0, 30.0, [hog])
        for t in range(5, 61, 5):
            ctl.tick(float(t), 30.0, [hog])
        self.assertEqual(log["restored"], [])

    def test_03_never_more_than_max_throttled(self):
        paths = [f"/user.slice/user@1000.service/app.slice/h{i}.scope" for i in range(6)]
        ctl, log = _ctl()
        with patch.object(config, "FOCUS_MAX_THROTTLED", 3):
            ctl.on_stress_start(0.0, 60.0, [c(p, 100) for p in paths])
        self.assertEqual(len(log["throttled"]), 3)

    def test_04_reeval_adds_new_culprits_every_interval_only(self):
        ctl, log = _ctl()
        ctl.on_stress_start(0.0, 60.0, [c(HOG, 150)])
        ctl.tick(2.0, 60.0, [c(HOG, 150), c(OTHER, 150)])  # too soon
        self.assertEqual(log["throttled"], ["hog.scope"])
        ctl.tick(5.0, 60.0, [c(HOG, 150), c(OTHER, 150)])
        self.assertEqual(log["throttled"], ["hog.scope", "build.scope"])

    def test_05_quiet_unit_is_restored_after_release_window(self):
        ctl, log = _ctl()
        ctl.on_stress_start(0.0, 60.0, [c(HOG, 150)])
        for t in range(5, 31, 5):
            ctl.tick(float(t), 40.0, [])
        self.assertEqual(log["restored"], [])
        ctl.tick(40.0, 40.0, [])
        self.assertEqual(log["restored"], ["hog.scope"])
        self.assertEqual(log["actions"][-1]["action"], "restore")

    def test_06_busy_again_resets_the_quiet_timer(self):
        ctl, log = _ctl()
        ctl.on_stress_start(0.0, 60.0, [c(HOG, 150)])
        ctl.tick(5.0, 40.0, [])
        ctl.tick(10.0, 40.0, [c(HOG, 100)])
        for t in (15.0, 20.0, 25.0, 30.0, 35.0, 40.0):
            ctl.tick(t, 40.0, [])
        self.assertEqual(log["restored"], [])

    def test_07_restore_all_undoes_everything(self):
        ctl, log = _ctl()
        ctl.on_stress_start(0.0, 60.0, [c(HOG, 150), c(OTHER, 150)])
        ctl.restore_all(10.0, 5.0, "stress ended")
        self.assertEqual(sorted(log["restored"]), ["build.scope", "hog.scope"])
        self.assertEqual(ctl.active, {})

    def test_08_psi_30s_after_is_recorded(self):
        ctl, log = _ctl()
        ctl.on_stress_start(0.0, 60.0, [c(HOG, 150)])
        ctl.tick(31.0, 22.0, [c(HOG, 150)])
        self.assertEqual(log["psi_after"], [(1, 22.0)])

    def test_09_failed_throttle_is_not_tracked(self):
        ctl, log = _ctl()
        ctl._throttle = lambda unit: False
        ctl.on_stress_start(0.0, 60.0, [c(HOG, 150)])
        self.assertEqual(ctl.active, {})
        self.assertEqual(log["actions"], [])


if __name__ == "__main__":
    unittest.main()
