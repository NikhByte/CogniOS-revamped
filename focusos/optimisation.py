"""Resource Optimization Engine for applying process scheduling policies based on deterministic workload attribution."""

import os
import sqlite3
import time
import sys
import json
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
    piter = getattr(psutil, "process_iter", None)
    if (
        getattr(piter, "__module__", None) != "psutil"
        or getattr(piter, "__name__", None) != "process_iter"
    ):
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

        if conn is not None and actions_log:
            for rec in actions_log:
                if rec.get("success"):
                    db_events.append((
                        now,
                        int(rec["pid"]),
                        rec["process_name"],
                        workload,
                        "nice",
                        rec["old_value"],
                        rec["new_value"],
                        rec["reason"],
                        1,
                    ))
            if db_events:
                db.write_optimization_events_batch(conn, db_events)

        return actions_log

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
            try:
                proc.nice(target_nice)
                if affinity_pin and fg_cores:
                    proc.cpu_affinity(fg_cores)
                if policy_dict.get("io_priority") == "high" and hasattr(proc, "ionice"):
                    proc.ionice(psutil.IOPRIO_CLASS_BE, 0)

                action_record = {
                    "pid": pid,
                    "process_name": p_name,
                    "workload": workload,
                    "action": f"nice -> {target_nice}",
                    "old_value": str(old_nice),
                    "new_value": str(target_nice),
                    "reason": f"Target process for {workload}",
                    "success": True,
                }
                actions_log.append(action_record)
                if conn is not None:
                    db_events.append((
                        now, pid, p_name, workload,
                        "nice", str(old_nice), str(target_nice),
                        action_record["reason"], 1,
                    ))
            except (psutil.AccessDenied, psutil.NoSuchProcess) as e:
                if not already_tracked and pid in newly_saved_pids:
                    newly_saved_pids.discard(pid)
                    _registry.pop(pid, None)
                if target_nice < 0 and isinstance(e, psutil.AccessDenied):
                    fg_nice_denied = True
                actions_log.append({
                    "pid": pid, "process_name": p_name, "workload": workload,
                    "action": "nice_failed", "old_value": str(old_nice), "new_value": str(target_nice),
                    "reason": str(e), "success": False,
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
                try:
                    proc.nice(bg_nice)
                    if affinity_pin and bg_cores:
                        proc.cpu_affinity(bg_cores)
                    if policy_dict.get("io_priority") == "high" and hasattr(proc, "ionice"):
                        proc.ionice(psutil.IOPRIO_CLASS_IDLE)

                    action_record = {
                        "pid": pid,
                        "process_name": p_name,
                        "workload": workload,
                        "action": f"depress_nice -> {bg_nice}",
                        "old_value": str(old_nice),
                        "new_value": str(bg_nice),
                        "reason": f"Background process during {workload}",
                        "success": True,
                    }
                    actions_log.append(action_record)
                    if conn is not None:
                        db_events.append((
                            now, pid, p_name, workload,
                            "nice", str(old_nice), str(bg_nice),
                            action_record["reason"], 1,
                        ))
                except (psutil.AccessDenied, psutil.NoSuchProcess):
                    if not already_tracked and pid in newly_saved_pids:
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
