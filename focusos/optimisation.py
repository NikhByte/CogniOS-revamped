"""Resource Optimization Engine for applying process scheduling policies based on deterministic workload attribution."""

import os
import sqlite3
import time
import sys
import json
import shutil
import psutil

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from config import DB_PATH, RULE_SYSTEM_CPU_CONTENTION
from focusos.kernel import get_rust_kernel
from focusos.rules.process_vocab import is_protected_process, match_process_to_bucket
from focusos.process_state import (
    _ensure_loaded,
    _registry,
    save_original,
    save_originals_batch,
    restore_all,
    restore_process,
    is_tracked,
)
import db

_SELF_UID = os.geteuid() if hasattr(os, "geteuid") else None
try:
    _CLK_TCK = float(os.sysconf("SC_CLK_TCK"))
except (AttributeError, ValueError, OSError):
    _CLK_TCK = 100.0

_ORIG_MATCH_PROCESS_TO_BUCKET = match_process_to_bucket
_ORIG_SAVE_ORIGINAL = save_original

ACTUATION_CAP_SYS_NICE = "CAP_SYS_NICE"
ACTUATION_CGROUP_V2_SYSTEMD_USER = "CGROUP_V2_SYSTEMD_USER"
ACTUATION_ADVISORY_ONLY = "ADVISORY_ONLY"


def _has_cap_sys_nice() -> bool:
    if _SELF_UID == 0:
        return True
    try:
        import resource
        soft, _hard = resource.getrlimit(resource.RLIMIT_NICE)
        if soft >= 40:
            return True
    except Exception:
        pass
    try:
        with open("/proc/self/status", "r", encoding="utf-8") as fh:
            for line in fh:
                if line.startswith("CapEff:"):
                    cap_eff = int(line.split(":", 1)[1].strip(), 16)
                    # CAP_SYS_NICE = bit 23
                    return bool(cap_eff & (1 << 23))
    except Exception:
        pass
    return False


def _has_systemd_user_cgroup_v2() -> bool:
    """Return whether the current user session can host transient cgroup-v2 units.

    This is deliberately a capability probe, not proof that a process has been
    attached to a scope. Callers must still verify cgroup membership/readback
    before reporting an optimization as applied.
    """
    if sys.platform != "linux" or not os.path.isfile("/sys/fs/cgroup/cgroup.controllers"):
        return False
    if shutil.which("systemctl") is None:
        return False
    uid = os.geteuid() if hasattr(os, "geteuid") else None
    if uid is None:
        return False
    return os.path.exists(f"/run/user/{uid}/bus")


def get_actuation_mode() -> str:
    """Describe the strongest scheduling mechanism available to this session."""
    if _has_cap_sys_nice():
        return ACTUATION_CAP_SYS_NICE
    if _has_systemd_user_cgroup_v2():
        return ACTUATION_CGROUP_V2_SYSTEMD_USER
    return ACTUATION_ADVISORY_ONLY


def _is_live_psutil_process_iter() -> bool:
    piter = getattr(psutil, "process_iter", None)
    return (
        getattr(piter, "__module__", None) == "psutil"
        and getattr(piter, "__name__", None) == "process_iter"
    )


def _advisory_record(workload: str, reason: str) -> dict:
    return {
        "pid": 0,
        "process_name": "SYSTEM",
        "workload": workload,
        "action": "advisory_only",
        "old_value": "UNCHANGED",
        "new_value": "UNCHANGED",
        "reason": reason,
        "success": False,
        "applied": False,
        "verified": False,
        "status": "advisory",
        "actuation_mode": ACTUATION_ADVISORY_ONLY,
    }


def _verified_nice_change(proc, expected, old_value) -> bool:
    """Verify a non-no-op nice change through a fresh process readback."""
    if int(old_value) == int(expected):
        return False
    try:
        return int(proc.nice()) == int(expected)
    except (psutil.AccessDenied, psutil.NoSuchProcess, psutil.ZombieProcess, OSError):
        return False


def _ionice_value(value):
    """Normalize psutil's platform-specific ionice result for comparisons/logging."""
    if hasattr(value, "ioclass"):
        return (int(value.ioclass), int(value.value))
    if isinstance(value, (tuple, list)) and len(value) >= 2:
        return (int(value[0]), int(value[1]))
    return value


def _save_original_deferred(proc, workload: str):
    try:
        return save_original(proc, workload, persist=False)
    except TypeError:
        return save_original(proc, workload)


def is_protected(proc: psutil.Process) -> bool:
    """Returns True if process should never be modified (root, systemd, kernel threads, etc.)."""
    try:
        if proc.pid < 10:
            return True
        
        name = proc.name()
        if is_protected_process(name):
            return True

        # Protect processes owned by root unless explicitly configured otherwise
        try:
            if proc.username() == "root":
                return True
        except (psutil.AccessDenied, KeyError):
            pass

        return False
    except (psutil.NoSuchProcess, psutil.ZombieProcess):
        return True


_ORIG_IS_PROTECTED = is_protected


def _can_use_rust_actuation() -> bool:
    """Return True when the Linux Rust batch actuation fast path should be used."""
    if sys.platform != "linux":
        return False
    kernel = get_rust_kernel()
    if kernel is None or not hasattr(kernel, "apply_policy_batch_rs"):
        return False
    if not _is_live_psutil_process_iter():
        return False
    if is_protected is not _ORIG_IS_PROTECTED:
        return False
    if match_process_to_bucket is not _ORIG_MATCH_PROCESS_TO_BUCKET:
        return False
    if save_original is not _ORIG_SAVE_ORIGINAL:
        return False
    return True


def get_cores():
    """Returns lists of P-cores and E-cores for hybrid architectures, or empty lists if non-hybrid."""
    try:
        from collectors.cpu_topology import get_topology
        topo = get_topology()
        if topo.is_hybrid:
            return topo.p_cores, topo.e_cores
        return [], []
    except Exception:
        return [], []


def get_active_network_interface() -> str:
    """Detects primary active network interface."""
    try:
        if os.path.exists("/proc/net/route"):
            with open("/proc/net/route") as f:
                for line in f:
                    fields = line.strip().split()
                    if len(fields) >= 4 and fields[1] == '00000000' and int(fields[3], 16) & 2:
                        return fields[0]
    except Exception:
        pass
    
    try:
        stats = psutil.net_if_stats()
        for iface, stat in stats.items():
            if stat.isup and iface != 'lo':
                return iface
    except Exception:
        pass
    return "eth0"


def apply_policy(policy_dict: dict, state: dict, conn=None) -> list[dict]:
    """Applies optimization policy based on rule engine evidence and process state registry.
    
    Args:
        policy_dict: Dict containing policy parameters (target_bucket_nice, background_nice, etc.)
        state: Dict containing current workload state and evidence
        conn: Optional SQLite connection for writing optimization_events
    """
    workload = policy_dict.get("workload", "UNKNOWN")
    if workload in ("IDLE", "UNKNOWN"):
        if workload == "IDLE":
            restore_workload_state(conn)
        return []

    actuation_mode = get_actuation_mode()

    target_nice = policy_dict.get("target_bucket_nice", 0)
    bg_nice = policy_dict.get("background_nice", 0)
    affinity_pin = bool(policy_dict.get("affinity_pin", False))
    target_pids = set(state.get("target_pids", []))

    actions_log = []
    db_events = []
    newly_saved_pids = set()
    now = time.time()

    # Hardware core assignment (used only when policy enables affinity_pin)
    if affinity_pin:
        total_cores = os.cpu_count() or 4
        p_cores, e_cores = get_cores()
        fg_cores = p_cores if p_cores else [c for c in range(total_cores) if c % 2 == 0] or [0]
        bg_cores = e_cores if e_cores else [c for c in range(total_cores) if c % 2 != 0] or [total_cores - 1]
    else:
        fg_cores = []
        bg_cores = []

    if _can_use_rust_actuation():
        kernel = get_rust_kernel()
        target_db = _ensure_loaded()
        tracked_pids = [int(p) for p in _registry.keys()]
        io_priority_high = policy_dict.get("io_priority") == "high"
        actions_log, newly_saved_entries = kernel.apply_policy_batch_rs(
            str(workload),
            int(target_nice),
            int(bg_nice),
            bool(affinity_pin),
            [int(c) for c in fg_cores],
            [int(c) for c in bg_cores],
            bool(io_priority_high),
            [int(p) for p in target_pids],
            tracked_pids,
            bool(_has_cap_sys_nice()),
            _CLK_TCK,
        )
        entries_to_persist = []
        for entry in newly_saved_entries:
            pid = int(entry["pid"])
            if pid not in _registry:
                state_entry = {
                    "pid": pid,
                    "name": entry.get("name", ""),
                    "create_time": float(entry.get("create_time", 0.0)),
                    "starttime_ticks": entry.get("starttime_ticks"),
                    "original_nice": int(entry.get("original_nice", 0)),
                    "original_affinity": list(entry.get("original_affinity") or []),
                    "original_ionice": entry.get("original_ionice"),
                    "policy": workload,
                    "timestamp": now,
                }
                _registry[pid] = state_entry
                entries_to_persist.append(state_entry)

        if entries_to_persist:
            save_originals_batch(entries_to_persist, db_path=target_db)

        verified_actions = []
        for rec in actions_log:
            rec["actuation_mode"] = actuation_mode
            kernel_truth = (
                rec.get("success") is True
                and rec.get("applied") is True
                and rec.get("verified") is True
            )
            if kernel_truth:
                rec["status"] = "verified"
                verified_actions.append(rec)
                continue

            failed = dict(rec)
            failed["success"] = False
            if rec.get("applied"):
                failed.update({
                    "action": "actuation_unverified",
                    "status": rec.get("status") or "partial",
                    "reason": rec.get("reason") or "Kernel mutation did not pass complete readback",
                })
            else:
                failed.update({
                    "action": "advisory_only",
                    "status": "advisory",
                    "actuation_mode": ACTUATION_ADVISORY_ONLY,
                    "reason": rec.get("reason") or "No kernel scheduling change was applied",
                })
            verified_actions.append(failed)
        actions_log = verified_actions

        if conn is not None and actions_log:
            for rec in actions_log:
                if rec.get("success") and rec.get("applied") and rec.get("verified"):
                    try:
                        nice_changed = int(rec["old_value"]) != int(rec["new_value"])
                    except (KeyError, TypeError, ValueError):
                        nice_changed = False
                    if nice_changed:
                        event_action = "nice"
                    elif affinity_pin and io_priority_high:
                        event_action = "cpu_affinity+ionice"
                    elif affinity_pin:
                        event_action = "cpu_affinity"
                    elif io_priority_high:
                        event_action = "ionice"
                    else:
                        # A verified/applied Rust record without a changed
                        # primitive is internally inconsistent; do not persist it.
                        continue
                    db_events.append((
                        now,
                        int(rec["pid"]),
                        rec["process_name"],
                        workload,
                        event_action,
                        rec["old_value"],
                        rec["new_value"],
                        rec["reason"],
                        1,
                    ))
            if db_events:
                db.write_optimization_events_batch(conn, db_events)

        return actions_log

    # The Python fallback has no cgroup attachment implementation. On a live
    # system, never degrade into irreversible unprivileged nice changes merely
    # because the Rust actuator is unavailable. Test doubles retain the same
    # injectable fallback used by the unit suite.
    if _is_live_psutil_process_iter() and actuation_mode != ACTUATION_CAP_SYS_NICE:
        if target_nice == 0 and not target_pids:
            # There is no foreground actuation request, and depressing every
            # background task would be irreversible without CAP_SYS_NICE.
            return []
        return [_advisory_record(
            workload,
            "No verified CAP_SYS_NICE actuator is available; recommendations were not applied",
        )]

    target_candidates = []
    bg_candidates = []
    webrtc_browser_call = workload == "VIDEO_CALL" and bool(target_pids)

    for proc in psutil.process_iter(attrs=['pid', 'name']):
        try:
            pid = proc.info['pid']
            p_name = proc.info['name'] or ""
            if is_protected(proc):
                continue

            matched_bucket = match_process_to_bucket(p_name)
            is_target = pid in target_pids or matched_bucket == workload
            if is_target:
                target_candidates.append((proc, pid, p_name))
            elif webrtc_browser_call and matched_bucket == "BROWSING":
                # Do not depress sibling browser helpers when WebRTC call runs inside a browser carrier.
                continue
            else:
                bg_candidates.append((proc, pid, p_name))
        except (psutil.NoSuchProcess, psutil.ZombieProcess, psutil.AccessDenied):
            continue

    fg_nice_denied = False
    for proc, pid, p_name in target_candidates:
        if target_nice == 0:
            continue
        try:
            old_nice = proc.nice()
            already_tracked = pid in _registry
            _save_original_deferred(proc, workload)
            if not already_tracked and pid in _registry:
                newly_saved_pids.add(pid)
            nice_verified = False
            try:
                proc.nice(target_nice)
                if not _verified_nice_change(proc, target_nice, old_nice):
                    raise RuntimeError("nice write did not pass kernel readback")
                nice_verified = True

                action_record = {
                    "pid": pid,
                    "process_name": p_name,
                    "workload": workload,
                    "action": f"nice -> {target_nice}",
                    "old_value": str(old_nice),
                    "new_value": str(target_nice),
                    "reason": f"Target process for {workload}",
                    "success": True,
                    "applied": True,
                    "verified": True,
                    "status": "verified",
                    "actuation_mode": actuation_mode,
                }
                actions_log.append(action_record)
                if conn is not None:
                    db_events.append((
                        now, pid, p_name, workload,
                        "nice", str(old_nice), str(target_nice),
                        action_record["reason"], 1,
                    ))

                if affinity_pin and fg_cores:
                    old_affinity = list(proc.cpu_affinity())
                    proc.cpu_affinity(fg_cores)
                    new_affinity = list(proc.cpu_affinity())
                    if set(new_affinity) == set(fg_cores) and set(old_affinity) != set(new_affinity):
                        affinity_record = {
                            "pid": pid, "process_name": p_name, "workload": workload,
                            "action": "cpu_affinity", "old_value": json.dumps(old_affinity),
                            "new_value": json.dumps(new_affinity),
                            "reason": f"Target core assignment for {workload}",
                            "success": True, "verified": True,
                            "applied": True, "status": "verified",
                            "actuation_mode": actuation_mode,
                        }
                        actions_log.append(affinity_record)
                        if conn is not None:
                            db_events.append((now, pid, p_name, workload, "cpu_affinity",
                                              affinity_record["old_value"], affinity_record["new_value"],
                                              affinity_record["reason"], 1))
                if policy_dict.get("io_priority") == "high" and hasattr(proc, "ionice"):
                    old_io = _ionice_value(proc.ionice())
                    proc.ionice(psutil.IOPRIO_CLASS_BE, 0)
                    new_io = _ionice_value(proc.ionice())
                    expected_io = (int(psutil.IOPRIO_CLASS_BE), 0)
                    if new_io == expected_io and old_io != new_io:
                        io_record = {
                            "pid": pid, "process_name": p_name, "workload": workload,
                            "action": "ionice", "old_value": json.dumps(old_io),
                            "new_value": json.dumps(new_io),
                            "reason": f"Target I/O priority for {workload}",
                            "success": True, "verified": True,
                            "applied": True, "status": "verified",
                            "actuation_mode": actuation_mode,
                        }
                        actions_log.append(io_record)
                        if conn is not None:
                            db_events.append((now, pid, p_name, workload, "ionice",
                                              io_record["old_value"], io_record["new_value"],
                                              io_record["reason"], 1))
            except (psutil.AccessDenied, psutil.NoSuchProcess) as e:
                if not nice_verified and not already_tracked and pid in newly_saved_pids:
                    newly_saved_pids.discard(pid)
                    _registry.pop(pid, None)
                if target_nice < 0 and isinstance(e, psutil.AccessDenied):
                    fg_nice_denied = True
                actions_log.append({
                    "pid": pid, "process_name": p_name, "workload": workload,
                    "action": "nice_failed", "old_value": str(old_nice), "new_value": str(target_nice),
                    "reason": str(e), "success": False,
                    "applied": nice_verified, "verified": False,
                    "status": "partial" if nice_verified else "advisory",
                    "actuation_mode": actuation_mode if nice_verified else ACTUATION_ADVISORY_ONLY,
                })
            except (RuntimeError, OSError) as e:
                if not nice_verified and not already_tracked and pid in newly_saved_pids:
                    newly_saved_pids.discard(pid)
                    _registry.pop(pid, None)
                actions_log.append({
                    "pid": pid, "process_name": p_name, "workload": workload,
                    "action": "actuation_unverified", "old_value": str(old_nice),
                    "new_value": str(target_nice), "reason": str(e), "success": False,
                    "applied": nice_verified, "verified": False,
                    "status": "partial" if nice_verified else "advisory",
                    "actuation_mode": actuation_mode if nice_verified else ACTUATION_ADVISORY_ONLY,
                })
        except (psutil.NoSuchProcess, psutil.ZombieProcess, psutil.AccessDenied):
            continue

    # Avoid one-sided or irreversible background depression when foreground boost was denied
    # or when target_nice >= 0 without CAP_SYS_NICE (non-root Linux cannot restore +nice -> 0).
    allow_bg_depress = (
        bg_nice != 0
        and not fg_nice_denied
        and (_has_cap_sys_nice() or (target_nice < 0 and bool(target_candidates)))
    )
    if allow_bg_depress:
        for proc, pid, p_name in bg_candidates:
            try:
                old_nice = proc.nice()
                if old_nice >= bg_nice:
                    continue
                already_tracked = pid in _registry
                _save_original_deferred(proc, workload)
                if not already_tracked and pid in _registry:
                    newly_saved_pids.add(pid)
                nice_verified = False
                try:
                    proc.nice(bg_nice)
                    if not _verified_nice_change(proc, bg_nice, old_nice):
                        raise RuntimeError("nice write did not pass kernel readback")
                    nice_verified = True

                    action_record = {
                        "pid": pid,
                        "process_name": p_name,
                        "workload": workload,
                        "action": f"depress_nice -> {bg_nice}",
                        "old_value": str(old_nice),
                        "new_value": str(bg_nice),
                        "reason": f"Background process during {workload}",
                        "success": True,
                        "applied": True,
                        "verified": True,
                        "status": "verified",
                        "actuation_mode": actuation_mode,
                    }
                    actions_log.append(action_record)
                    if conn is not None:
                        db_events.append((
                            now, pid, p_name, workload,
                            "nice", str(old_nice), str(bg_nice),
                            action_record["reason"], 1,
                        ))
                    if affinity_pin and bg_cores:
                        old_affinity = list(proc.cpu_affinity())
                        proc.cpu_affinity(bg_cores)
                        new_affinity = list(proc.cpu_affinity())
                        if set(new_affinity) == set(bg_cores) and set(old_affinity) != set(new_affinity):
                            affinity_record = {
                                "pid": pid, "process_name": p_name, "workload": workload,
                                "action": "cpu_affinity", "old_value": json.dumps(old_affinity),
                                "new_value": json.dumps(new_affinity),
                                "reason": f"Background core assignment during {workload}",
                                "success": True, "verified": True,
                                "applied": True, "status": "verified",
                                "actuation_mode": actuation_mode,
                            }
                            actions_log.append(affinity_record)
                            if conn is not None:
                                db_events.append((now, pid, p_name, workload, "cpu_affinity",
                                                  affinity_record["old_value"], affinity_record["new_value"],
                                                  affinity_record["reason"], 1))
                    if policy_dict.get("io_priority") == "high" and hasattr(proc, "ionice"):
                        old_io = _ionice_value(proc.ionice())
                        proc.ionice(psutil.IOPRIO_CLASS_IDLE)
                        new_io = _ionice_value(proc.ionice())
                        expected_class = int(psutil.IOPRIO_CLASS_IDLE)
                        new_class = new_io[0] if isinstance(new_io, tuple) else new_io
                        old_class = old_io[0] if isinstance(old_io, tuple) else old_io
                        if new_class == expected_class and old_class != new_class:
                            io_record = {
                                "pid": pid, "process_name": p_name, "workload": workload,
                                "action": "ionice", "old_value": json.dumps(old_io),
                                "new_value": json.dumps(new_io),
                                "reason": f"Background I/O priority during {workload}",
                                "success": True, "verified": True,
                                "applied": True, "status": "verified",
                                "actuation_mode": actuation_mode,
                            }
                            actions_log.append(io_record)
                            if conn is not None:
                                db_events.append((now, pid, p_name, workload, "ionice",
                                                  io_record["old_value"], io_record["new_value"],
                                                  io_record["reason"], 1))
                except (psutil.AccessDenied, psutil.NoSuchProcess, RuntimeError, OSError):
                    if not nice_verified and not already_tracked and pid in newly_saved_pids:
                        newly_saved_pids.discard(pid)
                        _registry.pop(pid, None)
            except (psutil.NoSuchProcess, psutil.ZombieProcess, psutil.AccessDenied):
                continue

    if newly_saved_pids:
        entries = [_registry[p] for p in newly_saved_pids if p in _registry]
        if entries:
            save_originals_batch(entries)
    if conn is not None and db_events:
        db.write_optimization_events_batch(conn, db_events)

    return actions_log


def restore_workload_state(conn=None) -> int:
    """Restores all tracked processes to original scheduling state and logs restoration."""
    now = time.time()
    restored_count = restore_all()

    if conn and restored_count > 0:
        db.write_optimization_event(
            conn, now, 0, "SYSTEM", "RESTORE_ALL",
            "restore_all", "MODIFIED", "ORIGINAL",
            f"Restored {restored_count} process priorities to initial values", 1,
        )
    return restored_count


if __name__ == "__main__":
    current = psutil.Process()
    assert is_protected(current) is False or current.pid < 10 or current.username() == "root"
    print("[✔] optimisation module basic checks passed.")
