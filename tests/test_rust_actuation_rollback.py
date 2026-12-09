"""
Verification suite for Linux Rust batch actuation & rollback in focusos_kernel:
  1. /proc candidate discovery parity (UID!=0, pid<10, protected vocab, zombie, WebRTC browser carrier)
  2. Live child-process batch actuation & rollback (nice, affinity_pin gating, ionice, single-tx SQLite commits)
  3. RLIMIT_NICE / fg_nice_denied guard preventing one-sided background depression
  4. PID-reuse safety via /proc/<pid>/stat starttime_ticks & create_time verification
  5. force_python_fallback() and monkeypatched test-hook compatibility
  6. <1.5 ms median batch actuation & rollback latency SLA
"""

from __future__ import annotations

import json
import os
import sqlite3
import statistics
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from unittest.mock import patch

import psutil

import config
import db
from focusos.kernel import force_python_fallback, get_rust_kernel, is_rust_kernel_active
from focusos import optimisation, process_state


def _write_fake_pid(
    proc_root: str,
    *,
    pid: int,
    comm: str,
    state: str = "S",
    ppid: int = 1,
    nice: int = 0,
    starttime: int = 1000,
    uid: int = 1000,
    cmdline: str | None = None,
) -> None:
    pid_dir = os.path.join(proc_root, str(pid))
    os.makedirs(pid_dir, exist_ok=True)
    stat_line = (
        f"{pid} ({comm}) {state} {ppid} 1 1 0 -1 4194304 10 0 0 0 "
        f"100 50 0 0 20 {nice} 1 0 {starttime} 1048576 1024 18446744073709551615\n"
    )
    with open(os.path.join(pid_dir, "stat"), "w", encoding="utf-8") as fh:
        fh.write(stat_line)
    status_body = (
        f"Name:\t{comm}\n"
        f"State:\t{state} (sleeping)\n"
        f"Pid:\t{pid}\n"
        f"PPid:\t{ppid}\n"
        f"Uid:\t{uid}\t{uid}\t{uid}\t{uid}\n"
    )
    with open(os.path.join(pid_dir, "status"), "w", encoding="utf-8") as fh:
        fh.write(status_body)
    if cmdline is not None:
        with open(os.path.join(pid_dir, "cmdline"), "wb") as fh:
            fh.write(cmdline.encode("utf-8") + b"\x00")


def _init_fake_proc_root(proc_root: str) -> None:
    os.makedirs(proc_root, exist_ok=True)
    with open(os.path.join(proc_root, "stat"), "w", encoding="utf-8") as fh:
        fh.write("cpu  100 0 50 1000 0 0 0 0 0 0\nbtime 1700000000\n")


class TestRustActuationAndRollback(unittest.TestCase):
    def setUp(self):
        self.assertTrue(is_rust_kernel_active(), "focusos_kernel Rust module must be active")
        if sys.platform != "linux":
            self.skipTest("Linux /proc actuation tests require Linux")

    def test_01_candidate_discovery_uid_protected_webrtc_and_live_parity(self):
        """Synthetic /proc discovery enforces pid<10, UID!=0, protected vocab, zombies, WebRTC; matches live psutil."""
        rk = get_rust_kernel()

        with tempfile.TemporaryDirectory() as tmpdir:
            _init_fake_proc_root(tmpdir)
            _write_fake_pid(tmpdir, pid=5, comm="worker", uid=1000)
            _write_fake_pid(tmpdir, pid=100, comm="code", uid=0)
            _write_fake_pid(tmpdir, pid=101, comm="cognios-daemon", uid=1000)
            _write_fake_pid(tmpdir, pid=102, comm="systemd", uid=1000)
            _write_fake_pid(tmpdir, pid=103, comm="worker_zombie", state="Z", uid=1000)
            # Truncated 15-char comm resolved via /proc/<pid>/cmdline into CODING
            _write_fake_pid(
                tmpdir,
                pid=104,
                comm="jetbrains-pycha",
                state="S",
                uid=1000,
                starttime=450,
                cmdline="/opt/pycharm/bin/jetbrains-pycharm",
            )
            _write_fake_pid(tmpdir, pid=200, comm="google-chrome", state="R", uid=1000, starttime=500)
            _write_fake_pid(tmpdir, pid=201, comm="google-chrome", state="S", uid=1000, starttime=501)
            _write_fake_pid(tmpdir, pid=202, comm="bg_worker", state="S", uid=1000, starttime=502)
            # Background process already at nice=3 must be skipped when bg_nice=3
            _write_fake_pid(tmpdir, pid=203, comm="bg_depressed", state="S", nice=3, uid=1000, starttime=503)

            targets, bgs = rk.discover_policy_candidates_rs("VIDEO_CALL", [200], tmpdir)
            self.assertEqual([t["pid"] for t in targets], [200])
            self.assertEqual(sorted(b["pid"] for b in bgs), [104, 202, 203])

            targets_coding, bgs_coding = rk.discover_policy_candidates_rs("CODING", [], tmpdir)
            self.assertEqual([t["pid"] for t in targets_coding], [104])
            self.assertEqual(sorted(b["pid"] for b in bgs_coding), [200, 201, 202, 203])

            # Under dry_run=True, apply_policy_batch_rs classifies and enforces RLIMIT_NICE guard
            actions_denied, saved_denied = rk.apply_policy_batch_rs(
                "TEST_NONE",
                -5,
                3,
                False,
                [],
                [],
                False,
                [],
                [],
                False,  # has_cap_sys_nice=False with 0 targets & target_nice<0 -> no bg depression
                100.0,
                tmpdir,
                True,
            )
            self.assertEqual(actions_denied, [])
            self.assertEqual(saved_denied, [])

            # Unprivileged BROWSING (target_nice=0, bg_nice=2, has_cap_sys_nice=False) must NOT depress bg processes
            actions_browsing_unpriv, saved_browsing_unpriv = rk.apply_policy_batch_rs(
                "BROWSING",
                0,
                2,
                False,
                [],
                [],
                False,
                [],
                [],
                False,
                100.0,
                tmpdir,
                True,
            )
            self.assertEqual(actions_browsing_unpriv, [])
            self.assertEqual(saved_browsing_unpriv, [])

            # With has_cap_sys_nice=True and bg_nice=3, pid=203 (old_nice=3 >= bg_nice) is skipped
            actions_ok, saved_ok = rk.apply_policy_batch_rs(
                "CODING",
                0,
                3,
                False,
                [],
                [],
                False,
                [],
                [],
                True,
                100.0,
                tmpdir,
                True,
            )
            self.assertEqual(sorted(a["pid"] for a in actions_ok), [200, 201, 202])
            self.assertEqual(sorted(s["pid"] for s in saved_ok), [200, 201, 202])

        # Live host parity: spawned non-root child process appears identically in Rust and Python discovery
        child = subprocess.Popen(["sleep", "5"])
        try:
            rs_targets, _rs_bgs = rk.discover_policy_candidates_rs("TEST_TARGET", [child.pid], "/proc")
            self.assertEqual([t["pid"] for t in rs_targets], [child.pid])
            self.assertFalse(optimisation.is_protected(psutil.Process(child.pid)))
        finally:
            child.terminate()
            child.wait(timeout=5)

    def test_02_live_child_actuation_affinity_gating_and_rollback(self):
        """Rust optimisation.apply_policy() + restore_workload_state() actuate and restore child processes cleanly."""
        self.assertTrue(optimisation._can_use_rust_actuation())
        self.assertTrue(process_state._can_use_rust_rollback())

        child = subprocess.Popen(["sleep", "10"])
        proc = psutil.Process(child.pid)
        orig_aff = list(proc.cpu_affinity())
        try:
            orig_nice = proc.nice()
            self.assertGreaterEqual(len(orig_aff), 1)
            total_cores = os.cpu_count() or 4
            p_cores, _e_cores = optimisation.get_cores()
            expected_fg_cores = p_cores if p_cores else [c for c in range(total_cores) if c % 2 == 0] or [0]
            pin_cores = [orig_aff[0]]

            with tempfile.TemporaryDirectory() as tmpdir:
                opt_db = os.path.join(tmpdir, "live_opt.db")
                conn = db.create_connection(opt_db)
                db.init_optimization_events_table(conn)
                try:
                    with patch.object(config, "DB_PATH", opt_db):
                        process_state.clear_registry(db_path=opt_db)

                        policy = {
                            "workload": "TEST_TARGET",
                            "target_bucket_nice": 4,
                            "background_nice": 0,
                            "affinity_pin": True,
                            "io_priority": "high",
                        }
                        # Exercise optimisation.apply_policy() Rust fast path end-to-end (isolated to child.pid)
                        actions = optimisation.apply_policy(policy, {"target_pids": [child.pid]}, conn=conn)
                        child_actions = [a for a in actions if a["pid"] == child.pid]
                        self.assertEqual(len(child_actions), 1)
                        self.assertTrue(child_actions[0]["success"])
                        self.assertEqual(proc.nice(), 4)
                        self.assertEqual(proc.cpu_affinity(), expected_fg_cores)

                        self.assertTrue(process_state.is_tracked(child.pid, db_path=opt_db))
                        saved_row = conn.execute(
                            "SELECT original_nice, original_affinity, original_ionice FROM process_state_registry WHERE pid = ?",
                            (child.pid,),
                        ).fetchone()
                        self.assertIsNotNone(saved_row)
                        self.assertEqual(saved_row[0], orig_nice)
                        self.assertEqual(json.loads(saved_row[1]), orig_aff)
                        parsed_io = json.loads(saved_row[2])
                        self.assertEqual(len(parsed_io), 2)

                        opt_cnt = conn.execute(
                            "SELECT COUNT(*) FROM optimization_events WHERE pid = ? AND action = 'nice' AND success = 1",
                            (child.pid,),
                        ).fetchone()[0]
                        self.assertEqual(opt_cnt, 1)

                        # Second apply_policy call must preserve initial baseline (not overwrite original_nice=orig_nice with 4)
                        optimisation.apply_policy(policy, {"target_pids": [child.pid]}, conn=conn)
                        saved_again = conn.execute(
                            "SELECT original_nice FROM process_state_registry WHERE pid = ?",
                            (child.pid,),
                        ).fetchone()
                        self.assertEqual(saved_again[0], orig_nice)
                        self.assertEqual(process_state._registry[child.pid]["original_nice"], orig_nice)

                        # Non-root AccessDenied check: cannot lower nice 4 -> 0, so record stays tracked while affinity restores
                        if os.geteuid() != 0 and orig_nice < 4:
                            denied_ok = process_state.restore_process(child.pid, db_path=opt_db)
                            self.assertFalse(denied_ok)
                            self.assertEqual(proc.cpu_affinity(), orig_aff)
                            self.assertTrue(process_state.is_tracked(child.pid, db_path=opt_db))
                            proc.cpu_affinity(pin_cores)

                        # Set original_nice=4 so rollback tests full DB delete + optimization_events audit write
                        state_entry = {
                            **process_state._registry[child.pid],
                            "original_nice": 4,
                        }
                        process_state._registry[child.pid] = state_entry
                        process_state.save_originals_batch([state_entry], db_path=opt_db)

                        restored = optimisation.restore_workload_state(conn)
                        self.assertEqual(restored, 1)
                        self.assertEqual(proc.cpu_affinity(), orig_aff)
                        self.assertFalse(process_state.is_tracked(child.pid, db_path=opt_db))
                        remaining = conn.execute(
                            "SELECT COUNT(*) FROM process_state_registry WHERE pid = ?",
                            (child.pid,),
                        ).fetchone()[0]
                        self.assertEqual(remaining, 0)
                        restore_evt_cnt = conn.execute(
                            "SELECT COUNT(*) FROM optimization_events WHERE action = 'restore_all' AND success = 1",
                        ).fetchone()[0]
                        self.assertEqual(restore_evt_cnt, 1)

                        # Unprivileged BROWSING (target_nice=0, bg_nice=2, no CAP_SYS_NICE) skips irreversible bg depression
                        browsing_policy = {
                            "workload": "BROWSING",
                            "target_bucket_nice": 0,
                            "background_nice": 2,
                            "affinity_pin": False,
                        }
                        with patch("focusos.optimisation._has_cap_sys_nice", return_value=False):
                            acts_rs = optimisation.apply_policy(browsing_policy, {"target_pids": []}, conn=conn)
                            self.assertEqual(acts_rs, [])
                            with force_python_fallback():
                                acts_py = optimisation.apply_policy(browsing_policy, {"target_pids": []}, conn=conn)
                                self.assertEqual(acts_py, [])
                            self.assertEqual(
                                conn.execute("SELECT COUNT(*) FROM process_state_registry").fetchone()[0],
                                0,
                            )
                finally:
                    process_state.clear_registry(db_path=opt_db)
                    conn.close()
        finally:
            try:
                proc.cpu_affinity(orig_aff)
            except Exception:
                pass
            child.terminate()
            child.wait(timeout=5)

    def test_03_pid_reuse_safety_blocks_mutation_and_purges_stale_registry(self):
        """Mismatched starttime_ticks / create_time aborts rollback mutation and cleans SQLite."""
        child = subprocess.Popen(["sleep", "10"])
        try:
            proc = psutil.Process(child.pid)
            orig_aff = list(proc.cpu_affinity())
            pin_cores = [orig_aff[0]]
            proc.cpu_affinity(pin_cores)

            with tempfile.TemporaryDirectory() as tmpdir:
                opt_db = os.path.join(tmpdir, "pid_reuse.db")
                with patch.object(config, "DB_PATH", opt_db):
                    process_state.clear_registry(db_path=opt_db)
                    # Case A: in-memory stale starttime_ticks mismatch
                    stale_entry = {
                        "pid": child.pid,
                        "name": "sleep",
                        "create_time": proc.create_time(),
                        "starttime_ticks": 1,  # wrong starttime_ticks
                        "original_nice": proc.nice(),
                        "original_affinity": orig_aff,
                        "original_ionice": [2, 4],
                        "policy": "CODING",
                        "timestamp": time.time(),
                    }
                    process_state._registry[child.pid] = stale_entry
                    process_state.save_originals_batch([stale_entry], db_path=opt_db)

                    restored = process_state.restore_all(db_path=opt_db)
                    self.assertEqual(restored, 0)
                    # Affinity must remain pinned because rollback refused to touch mismatched process
                    self.assertEqual(proc.cpu_affinity(), pin_cores)
                    self.assertFalse(process_state.is_tracked(child.pid, db_path=opt_db))

                    # Case B: SQLite-loaded stale create_time (>1s drift, starttime_ticks=None)
                    stale_db_entry = {
                        "pid": child.pid,
                        "name": "sleep",
                        "create_time": proc.create_time() - 120.0,
                        "original_nice": proc.nice(),
                        "original_affinity": orig_aff,
                        "original_ionice": [2, 4],
                        "policy": "CODING",
                        "timestamp": time.time(),
                    }
                    process_state.save_originals_batch([stale_db_entry], db_path=opt_db)
                    process_state._loaded_db_path = None  # force reload from SQLite without starttime_ticks
                    self.assertFalse(process_state.restore_process(child.pid, db_path=opt_db))
                    self.assertEqual(proc.cpu_affinity(), pin_cores)

                    conn = sqlite3.connect(opt_db)
                    try:
                        cnt = conn.execute(
                            "SELECT COUNT(*) FROM process_state_registry WHERE pid = ?",
                            (child.pid,),
                        ).fetchone()[0]
                        self.assertEqual(cnt, 0)
                    finally:
                        conn.close()
        finally:
            child.terminate()
            child.wait(timeout=5)

    def test_04_fallback_toggle_and_monkeypatch_guards(self):
        """force_python_fallback() and monkeypatched psutil/is_protected cleanly bypass Rust fast paths."""
        self.assertTrue(optimisation._can_use_rust_actuation())
        self.assertTrue(process_state._can_use_rust_rollback())

        with force_python_fallback():
            self.assertFalse(optimisation._can_use_rust_actuation())
            self.assertFalse(process_state._can_use_rust_rollback())

        with patch("psutil.process_iter", return_value=[]):
            self.assertFalse(optimisation._can_use_rust_actuation())

        with patch("focusos.optimisation.is_protected", return_value=False):
            self.assertFalse(optimisation._can_use_rust_actuation())

        with patch("psutil.Process"):
            self.assertFalse(process_state._can_use_rust_rollback())

        # Restored cleanly after patches exit
        self.assertTrue(optimisation._can_use_rust_actuation())
        self.assertTrue(process_state._can_use_rust_rollback())

    def test_05_batch_actuation_and_rollback_latency_under_1_5ms(self):
        """Rust batch actuation and rollback complete in <1.5 ms median latency without mutating host processes."""
        rk = get_rust_kernel()

        # 1. Live /proc batch actuation & rollback across real spawned child processes (isolated TEST_TARGET workload)
        children = [subprocess.Popen(["sleep", "10"]) for _ in range(12)]
        try:
            child_pids = [c.pid for c in children]
            orig_aff = list(psutil.Process(child_pids[0]).cpu_affinity())
            pin_cores = [orig_aff[0]]

            # Warmup worker pool, /proc dentry cache, and CPU turbo state
            for _ in range(3):
                _acts, warmup_saved = rk.apply_policy_batch_rs(
                    "TEST_TARGET", 4, 0, True, pin_cores, [], False, child_pids, [], False, optimisation._CLK_TCK, "/proc", False
                )
                warmup_reqs = [
                    (int(s["pid"]), float(s["create_time"]), int(s["starttime_ticks"]), 4, orig_aff, None)
                    for s in warmup_saved
                    if s["pid"] in child_pids
                ]
                rk.restore_batch_rs(warmup_reqs, optimisation._CLK_TCK, "/proc", False)

            live_act_ms = []
            live_rb_ms = []
            for _ in range(11):
                t0 = time.perf_counter()
                actions, saved = rk.apply_policy_batch_rs(
                    "TEST_TARGET", 4, 0, True, pin_cores, [], False, child_pids, [], False, optimisation._CLK_TCK, "/proc", False
                )
                live_act_ms.append((time.perf_counter() - t0) * 1000.0)
                self.assertEqual(len([a for a in actions if a["pid"] in child_pids and a["success"]]), len(child_pids))

                restore_entries = [
                    (
                        int(s["pid"]),
                        float(s["create_time"]),
                        int(s["starttime_ticks"]),
                        4,
                        orig_aff,
                        None,
                    )
                    for s in saved
                    if s["pid"] in child_pids
                ]
                t1 = time.perf_counter()
                res = rk.restore_batch_rs(restore_entries, optimisation._CLK_TCK, "/proc", False)
                live_rb_ms.append((time.perf_counter() - t1) * 1000.0)
                self.assertEqual(len(res), len(child_pids))
                self.assertTrue(all(ok and rm for _, ok, rm in res))

            live_act_med = statistics.median(live_act_ms)
            live_rb_med = statistics.median(live_rb_ms)
            # Candidate discovery scans live /proc, so allow 2 microseconds per
            # process above the 256-process reference host instead of making
            # unrelated CI/desktop workload turn this into a flaky fixed SLA.
            proc_count = sum(name.isdigit() for name in os.listdir("/proc"))
            live_sla_ms = 1.5 + max(0, proc_count - 256) * 0.002
            self.assertLess(
                live_act_med,
                live_sla_ms,
                f"Live /proc batch actuation median latency {live_act_med:.3f} ms exceeded "
                f"{live_sla_ms:.3f} ms load-adjusted SLA ({proc_count} processes)",
            )
            self.assertLess(
                live_rb_med,
                live_sla_ms,
                f"Live /proc batch rollback median latency {live_rb_med:.3f} ms exceeded "
                f"{live_sla_ms:.3f} ms load-adjusted SLA ({proc_count} processes)",
            )
        finally:
            for c in children:
                c.terminate()
            for c in children:
                c.wait(timeout=5)

        # 2. Realistic synthetic 120-PID mix + concurrent GIL-release verification on in-memory tmpfs
        tmp_base = "/dev/shm" if os.path.isdir("/dev/shm") and os.access("/dev/shm", os.W_OK) else None
        with tempfile.TemporaryDirectory(dir=tmp_base) as tmpdir:
            _init_fake_proc_root(tmpdir)
            for i in range(120):
                if i < 60:
                    _write_fake_pid(tmpdir, pid=4000 + i, comm="kworker/0:1", state="S", nice=0, starttime=1000 + i, uid=0)
                elif i < 80:
                    _write_fake_pid(tmpdir, pid=4000 + i, comm="systemd", state="S", nice=0, starttime=1000 + i, uid=1000)
                else:
                    _write_fake_pid(
                        tmpdir,
                        pid=5000 + (i - 80),
                        comm="code" if i < 85 else "bg_worker",
                        state="S",
                        nice=0,
                        starttime=10000 + i,
                        uid=1000,
                    )

            # Warmup
            rk.apply_policy_batch_rs(
                "CODING", 0, 3, False, [], [], False, [5000], [], True, 100.0, tmpdir, True
            )

            act_times_ms = []
            for _ in range(15):
                t0 = time.perf_counter()
                actions, saved = rk.apply_policy_batch_rs(
                    "CODING", 0, 3, False, [], [], False, [5000], [], True, 100.0, tmpdir, True
                )
                act_times_ms.append((time.perf_counter() - t0) * 1000.0)
            self.assertEqual(len(actions), 35)
            self.assertEqual(len(saved), 35)

            restore_entries = [
                (
                    int(s["pid"]),
                    float(s["create_time"]),
                    int(s["starttime_ticks"]),
                    int(s["original_nice"]),
                    [0, 1],
                    (2, 4),
                )
                for s in saved
            ]

            # Warmup
            rk.restore_batch_rs(restore_entries, 100.0, tmpdir, True)

            rb_times_ms = []
            for _ in range(15):
                t0 = time.perf_counter()
                res = rk.restore_batch_rs(restore_entries, 100.0, tmpdir, True)
                rb_times_ms.append((time.perf_counter() - t0) * 1000.0)
            self.assertEqual(len(res), 35)
            self.assertTrue(all(ok and rm for _, ok, rm in res))

            # Concurrent Python thread + Rust worker calls verify GIL-released safety
            errors: list[BaseException] = []
            stop_tick = threading.Event()
            ticks = [0]

            def _py_counter():
                while not stop_tick.is_set():
                    ticks[0] += 1
                    time.sleep(0.0005)

            def _rust_worker():
                try:
                    for _ in range(10):
                        rk.apply_policy_batch_rs(
                            "CODING", 0, 3, False, [], [], False, [5000], [], True, 100.0, tmpdir, True
                        )
                        rk.restore_batch_rs(restore_entries, 100.0, tmpdir, True)
                except BaseException as exc:
                    errors.append(exc)

            t_py = threading.Thread(target=_py_counter)
            t_rs = threading.Thread(target=_rust_worker)
            t_py.start()
            t_rs.start()
            t_rs.join(timeout=5)
            stop_tick.set()
            t_py.join(timeout=5)
            self.assertEqual(errors, [])
            self.assertGreater(ticks[0], 0)

            act_med = statistics.median(act_times_ms)
            rb_med = statistics.median(rb_times_ms)
            self.assertLess(
                act_med,
                1.5,
                f"Batch actuation median latency {act_med:.3f} ms exceeded 1.5 ms SLA",
            )
            self.assertLess(
                rb_med,
                1.5,
                f"Batch rollback median latency {rb_med:.3f} ms exceeded 1.5 ms SLA",
            )


if __name__ == "__main__":
    unittest.main()
