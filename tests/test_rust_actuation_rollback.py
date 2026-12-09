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
            _write_fake_pid(tmpdir, pid=200, comm="google-chrome", state="R", uid=1000, starttime=500)
            _write_fake_pid(tmpdir, pid=201, comm="google-chrome", state="S", uid=1000, starttime=501)
            _write_fake_pid(tmpdir, pid=202, comm="bg_worker", state="S", uid=1000, starttime=502)

            targets, bgs = rk.discover_policy_candidates_rs("VIDEO_CALL", [200], tmpdir)
            self.assertEqual([t["pid"] for t in targets], [200])
            self.assertEqual([b["pid"] for b in bgs], [202])

            # Under dry_run=True, apply_policy_batch_rs classifies and enforces RLIMIT_NICE guard
            actions_denied, saved_denied = rk.apply_policy_batch_rs(
                "CODING",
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

            # With has_cap_sys_nice=True and bg_nice=3, background candidates are actuated cleanly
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
            rs_targets, rs_bgs = rk.discover_policy_candidates_rs("CODING", [child.pid], "/proc")
            self.assertIn(child.pid, {t["pid"] for t in rs_targets})
            self.assertFalse(optimisation.is_protected(psutil.Process(child.pid)))
        finally:
            child.terminate()
            child.wait(timeout=5)

    def test_02_live_child_actuation_affinity_gating_and_rollback(self):
        """Rust apply_policy_batch_rs + restore_batch_rs mutate and restore live child processes safely."""
        rk = get_rust_kernel()
        child = subprocess.Popen(["sleep", "10"])
        try:
            proc = psutil.Process(child.pid)
            orig_nice = proc.nice()
            orig_aff = list(proc.cpu_affinity())
            self.assertGreaterEqual(len(orig_aff), 1)
            pin_cores = [orig_aff[0]]

            with tempfile.TemporaryDirectory() as tmpdir:
                opt_db = os.path.join(tmpdir, "live_opt.db")
                conn = db.create_connection(opt_db)
                db.init_optimization_events_table(conn)
                try:
                    # Actuate child via Rust batch API with affinity_pin=True and target_nice=4 (always permitted)
                    actions, saved = rk.apply_policy_batch_rs(
                        "CODING",
                        4,
                        0,
                        True,
                        pin_cores,
                        [],
                        True,
                        [child.pid],
                        [],
                        False,
                        optimisation._CLK_TCK,
                        "/proc",
                        False,
                    )
                    child_actions = [a for a in actions if a["pid"] == child.pid]
                    self.assertEqual(len(child_actions), 1)
                    self.assertTrue(child_actions[0]["success"])
                    self.assertEqual(proc.nice(), 4)
                    self.assertEqual(proc.cpu_affinity(), pin_cores)

                    child_saved = [s for s in saved if s["pid"] == child.pid]
                    self.assertEqual(len(child_saved), 1)
                    self.assertEqual(child_saved[0]["original_nice"], orig_nice)
                    self.assertEqual(child_saved[0]["original_affinity"], orig_aff)
                    self.assertIsInstance(child_saved[0]["original_ionice"], list)
                    self.assertEqual(len(child_saved[0]["original_ionice"]), 2)

                    # Persist via process_state.save_originals_batch & verify JSON [ioclass, value]
                    with patch.object(config, "DB_PATH", opt_db):
                        process_state.clear_registry(db_path=opt_db)
                        state_entry = {
                            **child_saved[0],
                            "original_nice": 4,  # keep nice=4 so non-root rollback verifies affinity/ionice restore
                            "policy": "CODING",
                            "timestamp": time.time(),
                        }
                        process_state._registry[child.pid] = state_entry
                        process_state.save_originals_batch([state_entry], db_path=opt_db)

                        row = conn.execute(
                            "SELECT original_ionice FROM process_state_registry WHERE pid = ?",
                            (child.pid,),
                        ).fetchone()
                        self.assertIsNotNone(row)
                        parsed_io = json.loads(row[0])
                        self.assertEqual(len(parsed_io), 2)

                        # Restore via Rust-backed process_state.restore_all
                        self.assertTrue(process_state._can_use_rust_rollback())
                        restored = process_state.restore_all(db_path=opt_db)
                        self.assertEqual(restored, 1)
                        self.assertEqual(proc.cpu_affinity(), orig_aff)
                        self.assertFalse(process_state.is_tracked(child.pid, db_path=opt_db))
                        remaining = conn.execute(
                            "SELECT COUNT(*) FROM process_state_registry WHERE pid = ?",
                            (child.pid,),
                        ).fetchone()[0]
                        self.assertEqual(remaining, 0)
                finally:
                    conn.close()
        finally:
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
        """Rust batch actuation and rollback complete in <1.5 ms median latency."""
        rk = get_rust_kernel()

        # 1. Live /proc batch actuation & rollback across real spawned child processes
        children = [subprocess.Popen(["sleep", "10"]) for _ in range(12)]
        try:
            child_pids = [c.pid for c in children]
            orig_aff = list(psutil.Process(child_pids[0]).cpu_affinity())
            pin_cores = [orig_aff[0]]

            # Warmup
            rk.apply_policy_batch_rs(
                "CODING", 4, 0, True, pin_cores, [], False, child_pids, [], False, optimisation._CLK_TCK, "/proc", False
            )

            live_act_ms = []
            live_rb_ms = []
            for _ in range(11):
                t0 = time.perf_counter()
                actions, saved = rk.apply_policy_batch_rs(
                    "CODING", 4, 0, True, pin_cores, [], False, child_pids, [], False, optimisation._CLK_TCK, "/proc", False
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
            self.assertLess(
                live_act_med,
                1.5,
                f"Live /proc batch actuation median latency {live_act_med:.3f} ms exceeded 1.5 ms SLA",
            )
            self.assertLess(
                live_rb_med,
                1.5,
                f"Live /proc batch rollback median latency {live_rb_med:.3f} ms exceeded 1.5 ms SLA",
            )
        finally:
            for c in children:
                c.terminate()
            for c in children:
                c.wait(timeout=5)

        # 2. Realistic synthetic 120-PID mix (80 root/protected + 40 user processes) on in-memory tmpfs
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
