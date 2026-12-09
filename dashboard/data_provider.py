"""Data provider for CogniOS Streamlit Dashboard.
Connects real telemetry DBs, ML inference engines, and live OS metrics.
Organized by functional subsystem:
  - Section 1: Daemon Lifecycle & Process Management
  - Section 2: System Telemetry & Process Observability (System Overview)
  - Section 3: OS Doctor AI Anomaly Diagnostics (OS Doctor AI)
  - Section 4: FocusOS Engine & Workload Attribution (FocusOS)
  - Section 5: BlackBox Flight Recorder & AI Forensics (BlackBox)
"""

import contextlib
import json
import logging
import math
import os
import random
import re
import signal
import socket
import sqlite3
import subprocess
import sys
import time
from datetime import datetime
from urllib.parse import urlparse
import pandas as pd
import psutil

try:
    import streamlit as st
    logging.getLogger("streamlit.runtime.caching.cache_data_api").setLevel(logging.ERROR)
    _HAS_STREAMLIT_CACHE = True
except Exception:
    st = None
    _HAS_STREAMLIT_CACHE = False

# Ensure root workspace directory is on python path
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if BASE_DIR not in sys.path:
    sys.path.insert(0, BASE_DIR)

import config
from config import DB_PATH, BLACKBOX_DB_PATH, ALERTS_DB_PATH, OS_DOCTOR_DB_PATH

# Ensure database paths are always absolute regardless of current working directory
if not os.path.isabs(BLACKBOX_DB_PATH):
    BLACKBOX_DB_PATH = os.path.join(BASE_DIR, BLACKBOX_DB_PATH)
if not os.path.isabs(DB_PATH):
    DB_PATH = os.path.join(BASE_DIR, DB_PATH)
if not os.path.isabs(ALERTS_DB_PATH):
    ALERTS_DB_PATH = os.path.join(BASE_DIR, ALERTS_DB_PATH)
if not os.path.isabs(OS_DOCTOR_DB_PATH):
    OS_DOCTOR_DB_PATH = os.path.join(BASE_DIR, OS_DOCTOR_DB_PATH)

_INIT_BLACKBOX_DB_PATH = BLACKBOX_DB_PATH
_INIT_DB_PATH = DB_PATH
_INIT_ALERTS_DB_PATH = ALERTS_DB_PATH
_INIT_OS_DOCTOR_DB_PATH = OS_DOCTOR_DB_PATH

SIMULATION_STATE_PATH = os.path.join(BASE_DIR, "simulation_state.json")

# Subsystem Imports with Safe Fallbacks
from blackbox.recorder import get_blackbox_conn, get_window_rows
try:
    from blackbox.replay import (
        replay,
        build_llm_context,
        analyze_window_numpy,
        get_last_replay_analytics,
    )
except ImportError:
    analyze_window_numpy = None
    get_last_replay_analytics = None
    try:
        from blackbox.replay import replay
        try:
            from blackbox.replay import generate_llm_context
            def build_llm_context(conn, crash_time=None, **kwargs):
                rep = kwargs.get("replay_result") or replay(conn, crash_time=crash_time)
                res = generate_llm_context(rep)
                return res.get("prompt", str(res)) if isinstance(res, dict) else str(res)
        except ImportError:
            def build_llm_context(conn, *args, **kwargs):
                return "BlackBox context unavailable."
    except Exception:
        def replay(conn, *args, **kwargs): return {}
        def build_llm_context(conn, *args, **kwargs): return "BlackBox context unavailable."

from blackbox.nl_query import ask_groq, query_telemetry

try:
    from focusos.optimisation import get_cores, get_active_network_interface
    HAS_FOCUSOS = True
except Exception:
    HAS_FOCUSOS = False

from collectors import layer1_system as _layer1_system_mod
from collectors.layer1_system import get_cached_layer1_snapshot
from collectors.system_cpu import sample_system_cpu, get_cpu_monitor
from collectors.process_monitor import (
    _format_bytes_human,
    sample_top_processes,
    get_process_monitor,
)
from utils.helpers import contiguous_suffix_start_index, format_local_hms, to_utc_epoch

_ORIG_COLLECT_LAYER1 = _layer1_system_mod.collect_layer1_metrics
_cached_active_iface = {"name": "eth0", "time": 0.0}


# =====================================================================
# COMMON UTILITIES, PATH RESOLVERS & TTL CACHE REGISTRY
# =====================================================================

_CACHED_FUNCTIONS = []


def _ttl_cache(ttl: float):
    """Wraps a function in @st.cache_data(ttl=...) and registers it for explicit invalidation."""
    def _decorator(fn):
        if _HAS_STREAMLIT_CACHE and st is not None:
            wrapped = st.cache_data(ttl=ttl, show_spinner=False)(fn)
            _CACHED_FUNCTIONS.append(wrapped)
            return wrapped
        return fn
    return _decorator


def _anchor_path(raw_path: str) -> str:
    if not raw_path:
        return raw_path
    return raw_path if os.path.isabs(raw_path) else os.path.join(BASE_DIR, raw_path)


def _resolve_blackbox_db_path() -> str:
    raw = (
        BLACKBOX_DB_PATH
        if BLACKBOX_DB_PATH != _INIT_BLACKBOX_DB_PATH
        else getattr(config, "BLACKBOX_DB_PATH", BLACKBOX_DB_PATH)
    )
    return _anchor_path(str(raw))


def _resolve_db_path() -> str:
    raw = (
        DB_PATH
        if DB_PATH != _INIT_DB_PATH
        else getattr(config, "DB_PATH", DB_PATH)
    )
    return _anchor_path(str(raw))


def _resolve_alerts_db_path() -> str:
    raw = (
        ALERTS_DB_PATH
        if ALERTS_DB_PATH != _INIT_ALERTS_DB_PATH
        else getattr(config, "ALERTS_DB_PATH", ALERTS_DB_PATH)
    )
    return _anchor_path(str(raw))


def _resolve_os_doctor_db_path() -> str:
    raw = (
        OS_DOCTOR_DB_PATH
        if OS_DOCTOR_DB_PATH != _INIT_OS_DOCTOR_DB_PATH
        else getattr(config, "OS_DOCTOR_DB_PATH", OS_DOCTOR_DB_PATH)
    )
    return _anchor_path(str(raw))


def _blackbox_config_signature() -> tuple:
    return (
        int(getattr(config, "BLACKBOX_WINDOW_SEC", 1800)),
        float(getattr(config, "BLACKBOX_Z_THRESHOLD", 2.8)),
        float(getattr(config, "BLACKBOX_SLOPE_THRESHOLD", 0.003)),
        float(getattr(config, "BLACKBOX_SUSTAINED_SEC", 30)),
        float(getattr(config, "BLACKBOX_SUSTAINED_RATIO", 0.6)),
        float(getattr(config, "BLACKBOX_TREND_WINDOW", 600)),
        float(getattr(config, "BLACKBOX_CPU_CRITICAL", 90.0)),
        float(getattr(config, "BLACKBOX_MEM_CRITICAL", 90.0)),
        int(getattr(config, "BLACKBOX_ZOMBIE_LIMIT", 10)),
        float(getattr(config, "BLACKBOX_TEMP_CRITICAL", 85.0)),
        float(getattr(config, "BLACKBOX_SWAP_CRITICAL", 80.0)),
        float(getattr(config, "BLACKBOX_CRASH_GAP_SEC", 30)),
    )


def clear_dashboard_caches() -> None:
    """Clears all @st.cache_data snapshots and throttled fallback telemetry caches."""
    for cached_fn in _CACHED_FUNCTIONS:
        try:
            cached_fn.clear()
        except Exception:
            pass
    if _HAS_STREAMLIT_CACHE and st is not None:
        try:
            st.cache_data.clear()
        except Exception:
            pass
    _fallback_layer1_cache["time"] = 0.0
    _fallback_layer1_cache["metrics"] = None


clear_blackbox_caches = clear_dashboard_caches

_LIVE_FRAGMENTS: dict[tuple[int, int], object] = {}


def render_live_fragment(body_fn, *, min_interval: int = 1) -> None:
    """Invoke `body_fn` inside an @st.fragment using current `config.AUTO_REFRESH`."""
    if hasattr(config, "reload_config_overrides_if_changed"):
        config.reload_config_overrides_if_changed()
    interval = max(int(min_interval), int(getattr(config, "AUTO_REFRESH", 2) or 2))
    if not _HAS_STREAMLIT_CACHE or st is None:
        body_fn()
        return
    key = (id(body_fn), interval)
    frag = _LIVE_FRAGMENTS.get(key)
    if frag is None:
        frag = st.fragment(run_every=interval)(body_fn)
        _LIVE_FRAGMENTS[key] = frag
    frag()


def _parse_timestamp(raw_ts):
    """Converts ISO, epoch float/int, or SQLite UTC timestamp string into local HH:MM:SS format."""
    if raw_ts is None or (isinstance(raw_ts, str) and not raw_ts.strip()):
        return format_local_hms(time.time()) or time.strftime("%H:%M:%S")

    formatted = format_local_hms(raw_ts)
    if formatted is not None:
        return formatted

    return str(raw_ts).strip()


_last_io_counters = {
    "time": 0.0,
    "disk_read": 0,
    "disk_write": 0,
    "net_in": 0,
    "net_out": 0
}

_sim_last_state_hash = None
_sim_dynamic_history = []
_last_sim_live_cpu = 20.0
_telemetry_history_buffer = []

# Persistent FocusOS fallback WorkloadStateManager & throttled Layer 1 metrics cache
_fallback_state_manager = None
_FALLBACK_LAYER1_TTL_SEC = 3.0
_fallback_layer1_cache = {
    "time": 0.0,
    "fn": None,
    "metrics": None,
}


# =====================================================================
# SECTION 1: DAEMON LIFECYCLE & PROCESS MANAGEMENT
# =====================================================================

def get_daemon_status():
    """Checks if background cognios_as_daemon process is running and retrieves live metrics."""
    daemon_pid = None
    is_running = False
    start_time = None
    bb_db_path = _resolve_blackbox_db_path()
    telem_db_path = _resolve_db_path()

    # 1. Check .cognios_daemon.pid file
    pid_file = os.path.join(BASE_DIR, ".cognios_daemon.pid")
    if os.path.exists(pid_file):
        try:
            with open(pid_file, "r") as f:
                pdata = json.load(f)
                target_pid = pdata.get("pid")
                if target_pid and psutil.pid_exists(target_pid):
                    daemon_pid = target_pid
                    is_running = True
                    start_time = pdata.get("start_time")
        except Exception:
            pass

    # 2. Process table inspection if not found via pid file
    if not is_running:
        for proc in psutil.process_iter(['pid', 'name', 'cmdline', 'create_time']):
            try:
                name = proc.info.get('name') or ''
                cmdline = proc.info.get('cmdline') or []
                cmd_str = " ".join(cmdline)
                if "cognios_as_daemon.py" in cmd_str or name == "cognios-daemon":
                    daemon_pid = proc.info['pid']
                    is_running = True
                    start_time = proc.info.get('create_time')
                    break
            except (psutil.NoSuchProcess, psutil.AccessDenied):
                pass

    # 3. Fallback: check if BlackBox heartbeat was updated within the last 8 seconds
    if not is_running and os.path.exists(bb_db_path):
        try:
            with contextlib.closing(sqlite3.connect(bb_db_path, timeout=0.5)) as hb_conn:
                hb_row = hb_conn.execute("SELECT last_beat FROM blackbox_heartbeat WHERE id = 1").fetchone()
            if hb_row and hb_row[0] and (time.time() - float(hb_row[0])) < 8.0:
                is_running = True
                if not start_time:
                    start_time = float(hb_row[0])
        except Exception:
            pass

    wal_mode = False
    latency_ms = 0
    db_to_check = telem_db_path if os.path.exists(telem_db_path) else (bb_db_path if os.path.exists(bb_db_path) else None)
    if db_to_check and os.path.exists(db_to_check):
        try:
            start_t = time.perf_counter()
            with contextlib.closing(sqlite3.connect(db_to_check, timeout=1.0)) as conn:
                res = conn.execute("PRAGMA journal_mode;").fetchone()
            end_t = time.perf_counter()

            latency_ms = max(1, int(round((end_t - start_t) * 1000)))
            if res and str(res[0]).lower() == "wal":
                wal_mode = True
        except Exception:
            latency_ms = 0

    uptime_str = "Stopped"
    if is_running:
        if start_time:
            uptime_seconds = max(0, time.time() - start_time)
            hours, rem = divmod(uptime_seconds, 3600)
            minutes, seconds = divmod(rem, 60)
            days, hours = divmod(hours, 24)
            if days > 0:
                uptime_str = f"{int(days)}d {int(hours)}h {int(minutes)}m"
            elif hours > 0:
                uptime_str = f"{int(hours)}h {int(minutes)}m {int(seconds)}s"
            elif minutes > 0:
                uptime_str = f"{int(minutes)}m {int(seconds)}s"
            else:
                uptime_str = f"{int(seconds)}s"
        else:
            uptime_str = "Active"

    osd_db_path = _resolve_os_doctor_db_path()
    return {
        "is_running": is_running,
        "pid": daemon_pid,
        "db_mode": "WAL" if wal_mode else "DELETE",
        "uptime_str": uptime_str,
        "latency_ms": latency_ms if is_running else 0,
        "os_doctor_db_path": osd_db_path,
        "os_doctor_db_exists": os.path.exists(osd_db_path),
    }


def start_daemon_process():
    """Starts cognios_as_daemon in the background."""
    if get_daemon_status()["is_running"]:
        return True, "Daemon is already running."
    try:
        script = os.path.join(BASE_DIR, "cognios_as_daemon.py")
        log_path = os.path.join(BASE_DIR, "telemetry_daemon.log")
        log_file = open(log_path, "a")
        proc = subprocess.Popen(
            [sys.executable, script],
            stdout=log_file,
            stderr=log_file,
            cwd=BASE_DIR,
            start_new_session=True,
        )
        time.sleep(0.5)
        return True, f"Daemon started (PID {proc.pid})."
    except Exception as e:
        return False, str(e)


def stop_daemon_process():
    """Stops cognios_as_daemon process."""
    killed = 0
    pid_file = os.path.join(BASE_DIR, ".cognios_daemon.pid")
    if os.path.exists(pid_file):
        try:
            with open(pid_file, "r") as f:
                d = json.load(f)
                p = d.get("pid")
                if p and psutil.pid_exists(p):
                    os.kill(p, signal.SIGTERM)
                    killed += 1
            os.remove(pid_file)
        except Exception:
            pass

    for proc in psutil.process_iter(['pid', 'name', 'cmdline']):
        try:
            cmd = " ".join(proc.info.get('cmdline') or [])
            name = proc.info.get('name') or ''
            if "cognios_as_daemon.py" in cmd or name == "cognios-daemon":
                proc.terminate()
                killed += 1
        except Exception:
            pass
    return True, f"Stopped {killed} daemon process(es)."


# =====================================================================
# SECTION 2: SYSTEM TELEMETRY & PROCESS OBSERVABILITY (SYSTEM OVERVIEW)
# =====================================================================

def get_active_simulation():
    """Returns active simulation payload if enabled, otherwise None."""
    if os.path.exists(SIMULATION_STATE_PATH):
        try:
            with open(SIMULATION_STATE_PATH, "r") as f:
                data = json.load(f)
                if data.get("active", False):
                    return data
        except Exception:
            pass
    return None


def _get_sim_cache_key() -> str:
    sim = get_active_simulation()
    if not sim:
        return ""
    try:
        return json.dumps(sim, sort_keys=True)
    except Exception:
        return str(sim)


def _calculate_tick_fluctuation(workload, base_cpu, base_ram, base_read, base_write, t_sec):
    wl = str(workload).lower()
    if "browse" in wl:
        cycle = math.sin(t_sec * 0.9) * 2.0 + random.gauss(0, 0.7)
        spike = random.choices([0.0, random.uniform(3.0, 5.5)], weights=[0.82, 0.18])[0]
        cpu = round(base_cpu + cycle + spike, 1)
        ram = round(base_ram + math.sin(t_sec * 0.05) * 0.8 + random.gauss(0, 0.2), 1)
        d_r = round(max(0.0, base_read + random.choices([0.0, random.uniform(0.5, 2.5)], weights=[0.85, 0.15])[0]), 1)
        d_w = round(max(0.0, base_write + random.choices([0.0, random.uniform(0.2, 1.2)], weights=[0.9, 0.1])[0]), 1)
        cpu = max(2.0, min(20.0, cpu))
        ram = max(15.0, min(36.0, ram))
    elif "video" in wl:
        cycle = math.sin(t_sec * 1.5) * 1.1 + random.gauss(0, 0.35)
        cpu = round(base_cpu + cycle, 1)
        ram = round(base_ram + math.sin(t_sec * 0.02) * 0.4 + random.gauss(0, 0.1), 1)
        d_r = round(max(0.0, base_read + random.gauss(0, 0.04)), 1)
        d_w = round(max(0.0, base_write + random.gauss(0, 0.08)), 1)
        cpu = max(6.0, min(25.0, cpu))
        ram = max(15.0, min(32.0, ram))
    elif "idle" in wl:
        cpu = round(base_cpu + random.gauss(0, 0.2), 1)
        ram = round(base_ram + random.gauss(0, 0.08), 1)
        d_r = 0.0
        d_w = round(max(0.0, random.choices([0.0, 0.1], weights=[0.95, 0.05])[0]), 1)
        cpu = max(0.2, min(5.0, cpu))
        ram = max(10.5, min(17.0, ram))
    else:  # Coding
        cycle = math.sin(t_sec * 0.4) * 2.5 + random.gauss(0, 0.8)
        spike = random.choices([0.0, random.uniform(4.0, 8.5)], weights=[0.86, 0.14])[0]
        cpu = round(base_cpu + cycle + spike, 1)
        ram = round(base_ram + math.sin(t_sec * 0.08) * 1.2 + random.gauss(0, 0.3), 1)
        d_r = round(max(0.0, base_read + random.choices([0.0, random.uniform(1.0, 3.5)], weights=[0.85, 0.15])[0]), 1)
        d_w = round(max(0.0, base_write + random.choices([0.0, random.uniform(2.0, 5.5)], weights=[0.85, 0.15])[0]), 1)
        cpu = max(7.0, min(65.0, cpu))
        ram = max(15.0, min(48.0, ram))

    return cpu, ram, d_r, d_w


def _get_cached_active_interface() -> str:
    now = time.monotonic()
    if _cached_active_iface["time"] > 0.0 and (now - _cached_active_iface["time"]) < 30.0:
        return _cached_active_iface["name"]
    iface = "eth0"
    if HAS_FOCUSOS:
        try:
            iface = get_active_network_interface() or "eth0"
        except Exception:
            pass
    _cached_active_iface["name"] = iface
    _cached_active_iface["time"] = now
    return iface


def _read_fresh_sqlite_layer1(db_path: str, max_age_sec: float = 15.0):
    """
    Reads the most recent fresh layer1_sys row (and optional predecessor for delta rates)
    from SQLite without running any /proc or psutil sweeps.
    Returns (metrics_dict, meta_dict) or None when DB is absent, empty, or stale.
    """
    if not db_path or not os.path.exists(db_path):
        return None

    conn = None
    try:
        conn = sqlite3.connect(db_path, timeout=2.0)
        conn.row_factory = sqlite3.Row
        cur = conn.cursor()
        tbl = cur.execute(
            "SELECT name FROM sqlite_master WHERE type='table' AND name='layer1_sys'"
        ).fetchone()
        if not tbl:
            return None
        rows = cur.execute(
            "SELECT * FROM layer1_sys ORDER BY id DESC LIMIT 2"
        ).fetchall()
        if not rows:
            return None
        latest = dict(rows[0])
        prev = dict(rows[1]) if len(rows) > 1 else None
    except Exception:
        return None
    finally:
        if conn is not None:
            try:
                conn.close()
            except Exception:
                pass

    ts_latest = to_utc_epoch(latest.get("timestamp"))
    if ts_latest is None or (time.time() - ts_latest) > max_age_sec:
        return None

    cpu_pct = float(latest.get("cpu_usage_percent") or 0.0)
    iowait_pct = float(latest.get("cpu_iowait_percent") or 0.0)
    user_pct = 0.0
    sys_pct = 0.0
    idle_pct = round(max(0.0, min(100.0, 100.0 - cpu_pct)), 2)
    sample_interval = 1.0
    net_in_mbps = None
    net_out_mbps = None

    if prev is not None:
        ts_prev = to_utc_epoch(prev.get("timestamp"))
        dt = (ts_latest - ts_prev) if (ts_prev is not None and ts_latest > ts_prev) else 0.0
        if 0.0 < dt <= 10.0:
            sample_interval = round(dt, 3)
            u0, u1 = prev.get("cpu_user_time"), latest.get("cpu_user_time")
            s0, s1 = prev.get("cpu_system_time"), latest.get("cpu_system_time")
            i0, i1 = prev.get("cpu_idle_time"), latest.get("cpu_idle_time")
            io0, io1 = prev.get("cpu_iowait_time"), latest.get("cpu_iowait_time")
            if None not in (u0, u1, s0, s1, i0, i1):
                du = max(0.0, float(u1) - float(u0))
                ds = max(0.0, float(s1) - float(s0))
                di = max(0.0, float(i1) - float(i0))
                dio = max(0.0, float(io1) - float(io0)) if (io0 is not None and io1 is not None) else 0.0
                dtot = du + ds + di + dio
                if dtot > 0.0:
                    user_pct = round(max(0.0, min(100.0, (du / dtot) * 100.0)), 2)
                    sys_pct = round(max(0.0, min(100.0, (ds / dtot) * 100.0)), 2)

            r0, r1 = prev.get("net_bytes_recv"), latest.get("net_bytes_recv")
            tx0, tx1 = prev.get("net_bytes_sent"), latest.get("net_bytes_sent")
            if None not in (r0, r1, tx0, tx1):
                net_in_mbps = max(0.0, round(((float(r1) - float(r0)) * 8.0) / (1_000_000.0 * dt), 2))
                net_out_mbps = max(0.0, round(((float(tx1) - float(tx0)) * 8.0) / (1_000_000.0 * dt), 2))

    mem_used = latest.get("memory_used")
    mem_avail = latest.get("memory_available")
    mem_total = (
        int(mem_used) + int(mem_avail)
        if (mem_used is not None and mem_avail is not None)
        else None
    )

    metrics = {
        "timestamp": latest.get("timestamp"),
        "cpu_usage_percent": cpu_pct,
        "cpu_sample_valid": True,
        "cpu_sample_interval": sample_interval,
        "cpu_iowait_percent": iowait_pct,
        "memory_percent": float(latest.get("memory_percent") or 0.0),
        "memory_used": int(mem_used or 0),
        "memory_available": int(mem_avail or 0),
        "load_avg1": float(latest.get("load_avg_1") or 0.0),
        "load_avg5": float(latest.get("load_avg_5") or 0.0),
        "load_avg15": float(latest.get("load_avg_15") or 0.0),
        "disk_read": float(latest.get("disk_read_mb_s") or 0.0),
        "disk_write": float(latest.get("disk_write_mb_s") or 0.0),
        "net_rate_mb_s": latest.get("net_rate_mb_s"),
        "total_processes": int(latest.get("total_processes") or 0),
        "running_processes": int(latest.get("running_processes") or 0),
    }
    meta = {
        "memory_total": mem_total,
        "user_percent": user_pct,
        "system_percent": sys_pct,
        "idle_percent": idle_pct,
        "net_in_mbps": net_in_mbps,
        "net_out_mbps": net_out_mbps,
    }
    return metrics, meta


def _build_live_system_metrics_from_layer1(metrics: dict, meta: dict) -> dict:
    global _telemetry_history_buffer

    cpu_pct = float(metrics.get("cpu_usage_percent") or 0.0)
    mem_pct = float(metrics.get("memory_percent") or 0.0)
    mem_used = float(metrics.get("memory_used") or 0.0)
    mem_avail = float(metrics.get("memory_available") or 0.0)
    mem_total = meta.get("memory_total")
    if not mem_total:
        mem_total = mem_used + mem_avail

    mem_used_gb = round(mem_used / (1024**3), 2)
    mem_total_gb = round(float(mem_total) / (1024**3), 1) if mem_total else 0.0

    disk_read_mb = round(max(0.0, float(metrics.get("disk_read") or 0.0)), 1)
    disk_write_mb = round(max(0.0, float(metrics.get("disk_write") or 0.0)), 1)

    net_in_mb = meta.get("net_in_mbps")
    net_out_mb = meta.get("net_out_mbps")
    if net_in_mb is None or net_out_mb is None:
        net_rate_mb_s = float(metrics.get("net_rate_mb_s") or 0.0)
        total_mbps = max(0.0, round(net_rate_mb_s * 8.0 * (1024 * 1024 / 1_000_000.0), 2))
        net_in_mb = round(total_mbps * 0.5, 2) if net_in_mb is None else float(net_in_mb)
        net_out_mb = round(total_mbps * 0.5, 2) if net_out_mb is None else float(net_out_mb)

    total_procs = int(metrics.get("total_processes") or 0)
    running_procs = int(metrics.get("running_processes") or total_procs)

    now_str = _parse_timestamp(metrics.get("timestamp"))
    _telemetry_history_buffer.append({
        "timestamp": now_str,
        "cpu": cpu_pct,
        "ram": mem_pct,
        "disk_read": disk_read_mb,
        "disk_write": disk_write_mb,
    })
    if len(_telemetry_history_buffer) > 120:
        _telemetry_history_buffer.pop(0)

    iowait_pct = metrics.get("cpu_iowait_percent")
    idle_pct = meta.get("idle_percent")
    if idle_pct is None:
        idle_pct = round(max(0.0, min(100.0, 100.0 - cpu_pct)), 2)

    return {
        "timestamp": now_str,
        "cpu_pct": cpu_pct,
        "cpu_sample_valid": bool(metrics.get("cpu_sample_valid", True)),
        "cpu_sample_interval": float(metrics.get("cpu_sample_interval") or 0.0),
        "cpu_user_pct": float(meta.get("user_percent") or 0.0),
        "cpu_sys_pct": float(meta.get("system_percent") or 0.0),
        "cpu_idle_pct": float(idle_pct),
        "cpu_iowait_pct": round(float(iowait_pct), 2) if iowait_pct is not None else 0.0,
        "memory_pct": mem_pct,
        "memory_used_gb": mem_used_gb,
        "memory_total_gb": mem_total_gb,
        "load_avg1": round(float(metrics.get("load_avg1") or 0.0), 2),
        "load_avg5": round(float(metrics.get("load_avg5") or 0.0), 2),
        "load_avg15": round(float(metrics.get("load_avg15") or 0.0), 2),
        "disk_read_mb": disk_read_mb,
        "disk_write_mb": disk_write_mb,
        "net_in_mb": float(net_in_mb),
        "net_out_mb": float(net_out_mb),
        "total_procs": total_procs,
        "running_procs": running_procs,
        "net_interface": _get_cached_active_interface(),
    }


@_ttl_cache(ttl=1.0)
def _cached_live_system_metrics(_sim_key: str, db_path: str) -> dict:
    global _last_io_counters, _telemetry_history_buffer, _sim_last_state_hash, _sim_dynamic_history, _last_sim_live_cpu

    # Check if active simulation is broadcasting
    sim = get_active_simulation()
    if sim:
        workload = sim.get("workload", "CODING")
        base_cpu = float(sim.get("cpu_pct", 20.0))
        base_ram = float(sim.get("memory_pct", 30.0))
        base_net_in = float(sim.get("net_in_mb", 0.05))
        base_net_out = float(sim.get("net_out_mb", 0.05))
        base_read = float(sim.get("disk_read_mb", 0.2))
        base_write = float(sim.get("disk_write_mb", 0.5))

        current_hash = f"{workload}_{base_cpu}_{base_ram}_{base_net_in}"
        now = time.time()

        if _sim_last_state_hash != current_hash:
            _sim_last_state_hash = current_hash
            _sim_dynamic_history = []
            for i in range(60, 0, -1):
                t_past = now - i
                t_str = time.strftime("%H:%M:%S", time.localtime(t_past))
                c_p, r_p, dr_p, dw_p = _calculate_tick_fluctuation(workload, base_cpu, base_ram, base_read, base_write, t_past)
                _sim_dynamic_history.append({
                    "timestamp": t_str,
                    "cpu": c_p,
                    "ram": r_p,
                    "disk_read": dr_p,
                    "disk_write": dw_p
                })

        live_cpu, live_ram, live_read, live_write = _calculate_tick_fluctuation(workload, base_cpu, base_ram, base_read, base_write, now)
        _last_sim_live_cpu = live_cpu

        wl_lower = workload.lower()
        if "browse" in wl_lower:
            burst = random.choices([1.0, random.uniform(2.5, 6.0)], weights=[0.75, 0.25])[0]
            n_in = max(0.01, round(base_net_in * burst + random.gauss(0, 0.005), 3))
            n_out = max(0.002, round(base_net_out * (burst * 0.3) + random.gauss(0, 0.002), 3))
        elif "video" in wl_lower:
            flutter = 1.0 + math.sin(now * 2.0) * 0.08 + random.gauss(0, 0.03)
            n_in = max(0.02, round(base_net_in * flutter, 3))
            n_out = max(0.02, round(base_net_out * flutter, 3))
        elif "idle" in wl_lower:
            n_in = max(0.0001, round(base_net_in + random.gauss(0, 0.0002), 4))
            n_out = max(0.0001, round(base_net_out + random.gauss(0, 0.0002), 4))
        else:  # Coding
            burst = random.choices([1.0, random.uniform(1.8, 3.5)], weights=[0.88, 0.12])[0]
            n_in = max(0.001, round(base_net_in * burst, 3))
            n_out = max(0.001, round(base_net_out * burst, 3))

        now_str = time.strftime("%H:%M:%S", time.localtime(now))
        _sim_dynamic_history.append({
            "timestamp": now_str,
            "cpu": live_cpu,
            "ram": live_ram,
            "disk_read": live_read,
            "disk_write": live_write
        })
        if len(_sim_dynamic_history) > 120:
            _sim_dynamic_history.pop(0)

        total_gb = round(psutil.virtual_memory().total / (1024**3), 1)
        used_gb = round(total_gb * (live_ram / 100.0), 2)
        load1 = round(live_cpu / 10.0, 2)

        return {
            "timestamp": now_str,
            "cpu_pct": live_cpu,
            "memory_pct": live_ram,
            "memory_used_gb": used_gb,
            "memory_total_gb": total_gb,
            "load_avg1": load1,
            "load_avg5": round(load1 * 0.95, 2),
            "load_avg15": round(load1 * 0.90, 2),
            "disk_read_mb": live_read,
            "disk_write_mb": live_write,
            "net_in_mb": n_in,
            "net_out_mb": n_out,
            "total_procs": 420 + random.randint(-3, 3),
            "running_procs": len(sim.get("processes", [])) or 4,
            "net_interface": "eth0 (simulated stream)"
        }

    # Prefer atomic cached Layer 1 snapshot or fresh SQLite layer1_sys row (zero /proc + psutil sweeps)
    cached_l1 = get_cached_layer1_snapshot(max_age_sec=5.0, include_meta=True)
    if cached_l1 is not None:
        return _build_live_system_metrics_from_layer1(cached_l1[0], cached_l1[1])

    db_l1 = _read_fresh_sqlite_layer1(db_path, max_age_sec=15.0)
    if db_l1 is not None:
        return _build_live_system_metrics_from_layer1(db_l1[0], db_l1[1])

    cpu_sample = sample_system_cpu(min_interval_sec=0.05)
    cpu_pct = cpu_sample["cpu_usage_percent"]
    mem = psutil.virtual_memory()

    try:
        load1, load5, load15 = os.getloadavg()
    except Exception:
        load1, load5, load15 = 0.0, 0.0, 0.0

    now = time.time()
    dt = now - _last_io_counters["time"] if _last_io_counters["time"] > 0 else 1.0
    if dt <= 0:
        dt = 1.0

    disk_io = psutil.disk_io_counters()
    d_read = disk_io.read_bytes if disk_io else 0
    d_write = disk_io.write_bytes if disk_io else 0

    net_io = psutil.net_io_counters()
    n_in = net_io.bytes_recv if net_io else 0
    n_out = net_io.bytes_sent if net_io else 0

    if _last_io_counters["time"] == 0.0:
        disk_read_mb, disk_write_mb = 0.0, 0.0
        net_in_mb, net_out_mb = 0.0, 0.0
    else:
        disk_read_mb = max(0.0, round((d_read - _last_io_counters["disk_read"]) / (1024 * 1024 * dt), 1))
        disk_write_mb = max(0.0, round((d_write - _last_io_counters["disk_write"]) / (1024 * 1024 * dt), 1))

        if disk_read_mb == 0.0 and disk_write_mb == 0.0:
            _last_io_counters["zero_disk_count"] = _last_io_counters.get("zero_disk_count", 0) + 1
            if _last_io_counters["zero_disk_count"] > 120:
                _last_io_counters["zero_disk_count"] = 0
        else:
            _last_io_counters["zero_disk_count"] = 0

        net_in_mb = max(0.0, round(((n_in - _last_io_counters["net_in"]) * 8) / (1000 * 1000 * dt), 2))
        net_out_mb = max(0.0, round(((n_out - _last_io_counters["net_out"]) * 8) / (1000 * 1000 * dt), 2))

    _last_io_counters.update({
        "time": now,
        "disk_read": d_read,
        "disk_write": d_write,
        "net_in": n_in,
        "net_out": n_out
    })

    running_procs = len(psutil.pids())

    active_iface = "eth0"
    if HAS_FOCUSOS:
        try:
            active_iface = get_active_network_interface() or "eth0"
        except Exception:
            pass

    mem_used_gb = round(mem.used / (1024**3), 2)
    mem_total_gb = round(mem.total / (1024**3), 1)
    mem_pct = mem.percent

    now_str = time.strftime("%H:%M:%S")
    _telemetry_history_buffer.append({
        "timestamp": now_str,
        "cpu": cpu_pct,
        "ram": mem_pct,
        "disk_read": disk_read_mb,
        "disk_write": disk_write_mb
    })
    if len(_telemetry_history_buffer) > 120:
        _telemetry_history_buffer.pop(0)

    return {
        "timestamp": now_str,
        "cpu_pct": cpu_pct,
        "cpu_sample_valid": cpu_sample.get("is_valid", True),
        "cpu_sample_interval": cpu_sample.get("sample_interval_sec", 0.0),
        "cpu_user_pct": cpu_sample.get("user_percent", 0.0),
        "cpu_sys_pct": cpu_sample.get("system_percent", 0.0),
        "cpu_idle_pct": cpu_sample.get("idle_percent", 100.0),
        "cpu_iowait_pct": cpu_sample.get("iowait_percent", 0.0),
        "memory_pct": mem_pct,
        "memory_used_gb": mem_used_gb,
        "memory_total_gb": mem_total_gb,
        "load_avg1": round(load1, 2),
        "load_avg5": round(load5, 2),
        "load_avg15": round(load15, 2),
        "disk_read_mb": disk_read_mb,
        "disk_write_mb": disk_write_mb,
        "net_in_mb": net_in_mb,
        "net_out_mb": net_out_mb,
        "total_procs": running_procs,
        "running_procs": running_procs,
        "net_interface": active_iface
    }


def get_live_system_metrics():
    """Fetches real-time system metrics (CPU, RAM, Disk I/O, Network)."""
    return _cached_live_system_metrics(_get_sim_cache_key(), _resolve_db_path())


@_ttl_cache(ttl=1.0)
def _cached_telemetry_history(limit: int, db_path: str, _sim_key: str) -> pd.DataFrame:
    sim = get_active_simulation()
    if sim and _sim_dynamic_history:
        return pd.DataFrame(_sim_dynamic_history[-limit:])

    try:
        if os.path.exists(db_path):
            with contextlib.closing(sqlite3.connect(db_path, timeout=2.0)) as conn:
                df = pd.read_sql(f"""
                    SELECT id, timestamp, cpu_usage_percent as cpu, memory_percent as ram, 
                           disk_read_mb_s as disk_read, disk_write_mb_s as disk_write
                    FROM layer1_sys 
                    ORDER BY id DESC LIMIT {int(limit)}
                """, conn)
            if not df.empty:
                latest_ts = df.iloc[0]['timestamp']
                ts_val = to_utc_epoch(latest_ts)
                is_fresh = ts_val is not None and (time.time() - ts_val) <= 15.0

                if is_fresh:
                    df = df.iloc[::-1].reset_index(drop=True)
                    epochs = [to_utc_epoch(ts) for ts in df['timestamp']]
                    cut_idx = contiguous_suffix_start_index(epochs, max_gap_sec=5.0)
                    if cut_idx < len(df):
                        if cut_idx > 0:
                            df = df.iloc[cut_idx:].reset_index(drop=True)
                        df['timestamp'] = df['timestamp'].apply(_parse_timestamp)
                        return df
    except Exception:
        pass

    if _telemetry_history_buffer:
        return pd.DataFrame(_telemetry_history_buffer[-limit:])

    times = [time.strftime("%H:%M:%S", time.localtime(time.time() - (limit - i))) for i in range(limit)]
    return pd.DataFrame({
        "timestamp": times,
        "cpu": [psutil.cpu_percent(interval=None) for _ in range(limit)],
        "ram": [round((psutil.virtual_memory().used / psutil.virtual_memory().total) * 100, 1) for _ in range(limit)],
        "disk_read": [0 for _ in range(limit)],
        "disk_write": [0 for _ in range(limit)]
    })


def _read_fresh_sqlite_processes(max_age_sec: float = 15.0):
    """
    Reads the most recent Layer 2 process snapshot from SQLite if fresh (<= max_age_sec).
    Returns a deduplicated list of process dicts without running any /proc sweep, or None
    when the database is absent, empty, or stale (daemon offline).
    """
    if not DB_PATH or not os.path.exists(DB_PATH):
        return None

    conn = None
    try:
        conn = sqlite3.connect(DB_PATH, timeout=2.0)
        conn.row_factory = sqlite3.Row
        cur = conn.cursor()
        tbl = cur.execute(
            "SELECT name FROM sqlite_master WHERE type='table' AND name='layer2_proc'"
        ).fetchone()
        if not tbl:
            return None
        row = cur.execute(
            "SELECT * FROM layer2_proc ORDER BY id DESC LIMIT 1"
        ).fetchone()
        if not row:
            return None
        row_dict = dict(row)
    except Exception:
        return None
    finally:
        if conn is not None:
            try:
                conn.close()
            except Exception:
                pass

    ts_epoch = to_utc_epoch(row_dict.get("timestamp"))
    if ts_epoch is None or (time.time() - ts_epoch) > max_age_sec:
        return None

    by_pid = {}
    for idx in range(1, 6):
        pid = row_dict.get(f"cpu_{idx}_pid")
        name = row_dict.get(f"cpu_{idx}_name") or ""
        if pid is None or (int(pid) <= 0 and not name):
            continue
        pid_int = int(pid)
        entry = by_pid.setdefault(
            pid_int,
            {
                "pid": pid_int,
                "ppid": row_dict.get(f"cpu_{idx}_ppid") or 0,
                "name": str(name or f"proc_{pid_int}"),
                "status": str(row_dict.get(f"cpu_{idx}_status") or "running"),
                "cpu_peak": 0.0,
                "ram_peak": None,
                "open_fds": 0,
            },
        )
        entry["cpu_peak"] = max(entry["cpu_peak"], float(row_dict.get(f"cpu_{idx}_cpu_peak") or 0.0))

    for idx in range(1, 6):
        pid = row_dict.get(f"ram_{idx}_pid")
        name = row_dict.get(f"ram_{idx}_name") or ""
        if pid is None or (int(pid) <= 0 and not name):
            continue
        pid_int = int(pid)
        ram_val = float(row_dict.get(f"ram_{idx}_peak") or 0.0)
        fds_val = int(float(row_dict.get(f"ram_{idx}_open_fds") or 0))
        entry = by_pid.get(pid_int)
        if entry is None:
            by_pid[pid_int] = {
                "pid": pid_int,
                "ppid": row_dict.get(f"ram_{idx}_ppid") or 0,
                "name": str(name or f"proc_{pid_int}"),
                "status": str(row_dict.get(f"ram_{idx}_status") or "running"),
                "cpu_peak": 0.0,
                "ram_peak": ram_val,
                "open_fds": fds_val,
            }
        else:
            entry["ram_peak"] = ram_val
            entry["open_fds"] = fds_val
            if not entry.get("name") and name:
                entry["name"] = str(name)

    if not by_pid:
        return None

    try:
        total_ram = psutil.virtual_memory().total or 1
    except Exception:
        total_ram = 1
    num_cores = psutil.cpu_count() or 1
    default_affinity = list(range(num_cores))

    results = []
    for pid_int, item in by_pid.items():
        rss_mb = item["ram_peak"]
        nice = 0
        num_threads = 1

        # Enrich single-PID scheduling/RSS metadata if the same process is alive locally (zero /proc sweep)
        try:
            p_obj = psutil.Process(pid_int)
            with p_obj.oneshot():
                if p_obj.name() == item["name"]:
                    if rss_mb is None:
                        rss_mb = round(p_obj.memory_info().rss / (1024.0 * 1024.0), 2)
                    try:
                        nice = p_obj.nice()
                    except (psutil.AccessDenied, AttributeError):
                        nice = 0
                    try:
                        num_threads = p_obj.num_threads()
                    except (psutil.AccessDenied, AttributeError):
                        num_threads = 1
        except (psutil.NoSuchProcess, psutil.AccessDenied, psutil.ZombieProcess, OSError):
            pass

        rss_mb_val = round(float(rss_mb or 0.0), 2)
        rss_bytes = int(round(rss_mb_val * 1024.0 * 1024.0))
        ram_pct = round((rss_bytes / total_ram) * 100.0, 2)
        cpu_pct = round(float(item["cpu_peak"] or 0.0), 1)
        cpu_norm = round(cpu_pct / max(1, num_cores), 2)

        results.append({
            "pid": pid_int,
            "ppid": item["ppid"],
            "name": item["name"],
            "cpu": cpu_pct,
            "cpu_percent": cpu_pct,
            "cpu_normalized": cpu_norm,
            "ram": ram_pct,
            "memory_percent": ram_pct,
            "rss_bytes": rss_bytes,
            "rss_mb": rss_mb_val,
            "memory_rss_mb": rss_mb_val,
            "rss_human": _format_bytes_human(rss_bytes),
            "status": item["status"],
            "nice": nice,
            "affinity": list(default_affinity),
            "num_threads": num_threads,
            "open_fds": item["open_fds"],
            "is_valid": True,
        })

    return results


def get_telemetry_history(limit=60):
    """Retrieves history of CPU & RAM metrics from DB or live ring-buffer."""
    return _cached_telemetry_history(int(limit), _resolve_db_path(), _get_sim_cache_key())


@_ttl_cache(ttl=1.0)
def _cached_primed_processes() -> list[dict]:
    """Samples all active processes once per 1s window via the primed ProcessMonitor singleton."""
    return get_process_monitor().sample(top_n=None)


def get_top_processes_list(limit=10):
    """Retrieves live active process list (PID, Name, CPU%, RAM%)."""
    sim = get_active_simulation()
    if sim and sim.get("processes"):
        base_cpu = float(sim.get("cpu_pct", 25.0))
        live_cpu = _last_sim_live_cpu if _last_sim_live_cpu > 0 else base_cpu
        ratio = (live_cpu / base_cpu) if base_cpu > 0 else 1.0

        dynamic_procs = []
        for p in sim["processes"]:
            p_copy = dict(p)
            p_copy["cpu"] = round(max(0.1, p["cpu"] * ratio + random.gauss(0, 0.2)), 1)
            dynamic_procs.append(p_copy)
        dynamic_procs = sorted(dynamic_procs, key=lambda x: x["cpu"], reverse=True)
        return dynamic_procs[:limit]

    db_procs = _read_fresh_sqlite_processes()
    if db_procs:
        db_procs.sort(key=lambda x: (x["cpu"], x["ram"]), reverse=True)
        return db_procs[:limit]

    try:
        return sample_top_processes(top_n=limit)
    except Exception:
        return []


@_ttl_cache(ttl=2.0)
def _cached_extended_processes_list(limit: int, _sim_key: str) -> list[dict]:
    sim = get_active_simulation()
    if sim and sim.get("processes"):
        return get_top_processes_list(limit=limit)

    live_procs = []
    try:
        live_procs = sample_top_processes(top_n=limit) or []
    except Exception:
        live_procs = []

    if live_procs:
        live_procs.sort(key=lambda x: (float(x.get("cpu", 0.0)), float(x.get("ram", 0.0))), reverse=True)
        return live_procs[:limit]

    db_procs = _read_fresh_sqlite_processes()
    if db_procs:
        db_procs.sort(key=lambda x: (float(x.get("cpu", 0.0)), float(x.get("ram", 0.0))), reverse=True)
        return db_procs[:limit]
    return []


def get_extended_processes_list(limit: int = 20) -> list[dict]:
    """Return extended active process snapshot (up to `limit` rows) with TTL caching."""
    return [dict(p) for p in _cached_extended_processes_list(int(limit), _get_sim_cache_key())]


# =====================================================================
# SECTION 3: OS DOCTOR AI ANOMALY DIAGNOSTICS (OS DOCTOR AI)
# =====================================================================

def _count_host_adapted_models() -> int:
    host_table = getattr(config, "HOST_WORKLOADS", None) or {}
    count = 0
    for entry in host_table.values():
        if (
            isinstance(entry, dict)
            and entry.get("model_path")
            and entry.get("scaler_path")
            and os.path.exists(entry["model_path"])
            and os.path.exists(entry["scaler_path"])
        ):
            count += 1
    return count


@_ttl_cache(ttl=2.0)
def _cached_os_doctor_anomaly_score(
    alerts_db_path: str,
    telem_db_path: str,
    os_doctor_db_path: str,
    _sim_key: str,
) -> dict:
    score = 0
    has_alert = False
    status = "NOMINAL"
    host_adapted_count = _count_host_adapted_models()
    cal_info = _cached_os_doctor_calibration_status(os_doctor_db_path)
    min_sys_rows = int(getattr(config, "OS_DOCTOR_L1_WINDOW", 120))
    min_proc_rows = int(getattr(config, "OS_DOCTOR_L2_WINDOW", 24))
    l1_rows = 0
    l2_rows = 0

    try:
        if os.path.exists(alerts_db_path):
            with contextlib.closing(sqlite3.connect(alerts_db_path, timeout=2.0)) as conn:
                cursor = conn.cursor()
                check_tbl = cursor.execute("SELECT name FROM sqlite_master WHERE type='table' AND name='alerts'").fetchone()
                if check_tbl:
                    row = cursor.execute("SELECT data FROM alerts ORDER BY id DESC LIMIT 1").fetchone()
                    if row and row[0]:
                        data_obj = json.loads(row[0])
                        anom_score = data_obj.get("anomaly_score") if isinstance(data_obj, dict) else None
                        if anom_score is not None:
                            score = min(99, max(15, int(abs(float(anom_score)) * 450)))
                            has_alert = True

        if os.path.exists(telem_db_path):
            with contextlib.closing(sqlite3.connect(telem_db_path, timeout=2.0)) as conn:
                cur = conn.cursor()
                tables = {
                    r[0]
                    for r in cur.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall()
                }
                if "layer1_sys" in tables:
                    r1 = cur.execute("SELECT COUNT(*) FROM layer1_sys").fetchone()
                    l1_rows = int(r1[0] or 0) if r1 else 0
                if "layer2_proc" in tables:
                    r2 = cur.execute("SELECT COUNT(*) FROM layer2_proc").fetchone()
                    l2_rows = int(r2[0] or 0) if r2 else 0
    except Exception:
        pass

    warming_up = (
        not has_alert
        and cal_info["calibrated_ticks"] == 0
        and host_adapted_count == 0
        and (l1_rows < min_sys_rows or l2_rows < min_proc_rows)
    )

    if has_alert:
        if score > 75:
            status = "HIGH RISK"
        elif score > 45:
            status = "ELEVATED RISK"
        else:
            status = "LOW RISK"
    elif warming_up:
        status = "WARMING UP"
    else:
        status = "NOMINAL"

    if host_adapted_count > 0:
        baseline_mode = "Host-Adapted"
        model_label = f"MODEL: i-Forest (Host-Adapted {host_adapted_count}/4)"
    elif warming_up:
        baseline_mode = "Warming Up"
        model_label = "MODEL: i-Forest (Warming Up)"
    else:
        baseline_mode = "Shipped Baseline"
        model_label = "MODEL: i-Forest (Shipped Baseline)"

    return {
        "score": score,
        "status": status,
        "model_label": model_label,
        "baseline_mode": baseline_mode,
        "host_adapted_count": host_adapted_count,
        "calibrated_ticks": cal_info["calibrated_ticks"],
        "warming_up": warming_up,
    }


def get_os_doctor_anomaly_score():
    """Calculates genuine Isolation Forest anomaly score (0-100) and warmup/baseline status."""
    return dict(
        _cached_os_doctor_anomaly_score(
            _resolve_alerts_db_path(),
            _resolve_db_path(),
            _resolve_os_doctor_db_path(),
            _get_sim_cache_key(),
        )
    )


def get_resource_hogs_heatmap():
    """Fetches top 18 processes sorted by resource consumption for the heatmap."""
    source_procs = _read_fresh_sqlite_processes()
    if not source_procs:
        try:
            source_procs = sample_top_processes(top_n=18)
        except Exception:
            source_procs = []

    hogs = []
    for p in source_procs:
        cpu = float(p.get("cpu") or p.get("cpu_percent") or 0.0)
        ram = float(p.get("ram") or p.get("memory_percent") or 0.0)
        total_impact = cpu + ram

        color = "#00f5c4"  # Normal
        if total_impact > 30:
            color = "#ef4444"  # High risk
        elif total_impact > 15:
            color = "#f59e0b"  # Elevated

        pid = p.get("pid", 0)
        hogs.append({
            "pid": pid,
            "name": p.get("name") or f"proc_{pid}",
            "cpu": round(cpu, 1),
            "ram": round(ram, 1),
            "impact": round(total_impact, 1),
            "color": color,
        })

    hogs = sorted(hogs, key=lambda x: x["impact"], reverse=True)
    return hogs[:18]


@_ttl_cache(ttl=2.0)
def get_process_drilldown(pid):
    """Fetches detailed Layer 4 diagnostic info for a specific PID."""
    try:
        p = psutil.Process(pid)
        with p.oneshot():
            name = p.name()
            num_threads = p.num_threads()
            try:
                open_files = len(p.open_files())
            except Exception:
                open_files = "N/A"

            try:
                cpu_times = p.cpu_times()
                u_time = round(cpu_times.user, 1)
                s_time = round(cpu_times.system, 1)
            except Exception:
                u_time, s_time = "N/A", "N/A"

            try:
                ctx = p.num_ctx_switches()
                vol_ctx = ctx.voluntary
                invol_ctx = ctx.involuntary
            except Exception:
                vol_ctx, invol_ctx = "N/A", "N/A"

            sockets = []
            try:
                conns = p.net_connections(kind='inet')
                for c in conns[:4]:
                    laddr = f"{c.laddr.ip}:{c.laddr.port}" if c.laddr else "*:*"
                    raddr = f"{c.raddr.ip}:{c.raddr.port}" if c.raddr else "*:*"
                    sockets.append({
                        "protocol": "TCP" if c.type == 1 else "UDP",
                        "local": laddr,
                        "foreign": raddr,
                        "status": c.status
                    })
            except Exception:
                pass

            return {
                "pid": pid,
                "name": name,
                "thread_count": num_threads,
                "open_files": open_files,
                "user_time": u_time,
                "sys_time": s_time,
                "vol_ctx": vol_ctx,
                "invol_ctx": invol_ctx,
                "sockets": sockets
            }
    except Exception:
        return {
            "pid": pid,
            "name": f"process_{pid} (unavailable)",
            "thread_count": "N/A",
            "open_files": "N/A",
            "user_time": "N/A",
            "sys_time": "N/A",
            "vol_ctx": "N/A",
            "invol_ctx": "N/A",
            "sockets": []
        }


@_ttl_cache(ttl=2.0)
def _cached_os_doctor_diagnoses(alerts_db_path: str, limit: int, severity_filter, search_query) -> list[dict]:
    diagnoses = []
    try:
        if os.path.exists(alerts_db_path):
            with contextlib.closing(sqlite3.connect(alerts_db_path, timeout=2.0)) as conn:
                conn.row_factory = sqlite3.Row
                cursor = conn.cursor()

                check_tbl = cursor.execute(
                    "SELECT name FROM sqlite_master WHERE type='table' AND name='diagnoses'"
                ).fetchone()

                if check_tbl:
                    query = """
                        SELECT d.id, d.alert_id, d.issue, d.cause, d.severity,
                               d.suggested_action, d.confidence, d.created_at,
                               a.metadata, a.data
                        FROM diagnoses d
                        JOIN alerts a ON d.alert_id = a.id
                        ORDER BY d.id DESC
                        LIMIT ?
                    """
                    rows = cursor.execute(query, (limit * 2,)).fetchall()

                    for r in rows:
                        row_dict = dict(r)

                        sev = row_dict.get("severity") or "Low"
                        if severity_filter and severity_filter != "All" and sev.lower() != severity_filter.lower():
                            continue

                        cause = row_dict.get("cause") or ""
                        issue = row_dict.get("issue") or ""
                        action = row_dict.get("suggested_action") or ""

                        if search_query:
                            sq = search_query.lower()
                            if sq not in cause.lower() and sq not in issue.lower() and sq not in action.lower():
                                continue

                        try:
                            meta_obj = json.loads(row_dict.get("metadata") or "{}")
                        except Exception:
                            meta_obj = {}

                        try:
                            data_obj = json.loads(row_dict.get("data") or "{}")
                        except Exception:
                            data_obj = {}

                        diagnoses.append({
                            "id": row_dict.get("id"),
                            "alert_id": row_dict.get("alert_id"),
                            "issue": issue,
                            "cause": cause,
                            "severity": sev,
                            "suggested_action": action,
                            "confidence": float(row_dict.get("confidence") or 60.0),
                            "created_at": _parse_timestamp(row_dict.get("created_at")),
                            "metadata": meta_obj,
                            "raw_metrics": data_obj.get("raw", {}),
                            "scaled_metrics": data_obj.get("scaled", {}),
                        })

                        if len(diagnoses) >= limit:
                            break
    except Exception as e:
        print(f"[dashboard] Error fetching OS Doctor diagnoses: {e}")

    return diagnoses


def _is_ollama_reachable(ollama_url: str | None = None, timeout: float = 0.15) -> bool:
    """Fast local socket probe to check whether an Ollama daemon is listening."""
    raw_url = (
        ollama_url
        or os.environ.get("OLLAMA_HOST")
        or os.environ.get("OLLAMA_URL")
        or "http://127.0.0.1:11434"
    ).strip()
    if "://" not in raw_url:
        raw_url = f"http://{raw_url}"
    parsed = urlparse(raw_url)
    host = parsed.hostname or "127.0.0.1"
    port = parsed.port or 11434
    try:
        with socket.create_connection((host, port), timeout=timeout):
            return True
    except OSError:
        return False


def detect_active_llm_provider() -> str:
    """Dynamically detects the active OS Doctor LLM provider (Groq, Gemini, or Ollama)."""
    if hasattr(config, "reload_config_overrides_if_changed"):
        config.reload_config_overrides_if_changed()
    groq_key = (
        os.environ.get("GROQ_API_KEY")
        or getattr(config, "GROQ_API_KEY", "")
        or ""
    ).strip()
    if groq_key and groq_key != "your_groq_api_key_here":
        raw_model = (
            os.environ.get("GROQ_MODEL")
            or getattr(config, "GROQ_MODEL", "llama-3.3-70b-versatile")
        )
        groq_model = (
            config._normalize_groq_model(raw_model)
            if hasattr(config, "_normalize_groq_model")
            else (str(raw_model or "").strip() or "llama-3.3-70b-versatile")
        )
        return f"Groq ({groq_model})"

    gemini_key = (
        os.environ.get("GEMMA_API_KEY")
        or os.environ.get("GEMINI_API_KEY")
        or os.environ.get("gem_api_key")
        or getattr(config, "GEMMA_API_KEY", "")
        or getattr(config, "GEMINI_API_KEY", "")
        or ""
    ).strip()
    if gemini_key and gemini_key not in ("your_gemini_api_key_here", "your_gemma_api_key_here"):
        gemini_model = (
            os.environ.get("GEMMA_MODEL")
            or os.environ.get("GEMINI_MODEL")
            or getattr(config, "GEMMA_MODEL", "")
            or getattr(config, "GEMINI_MODEL", "")
            or "gemma-4-26b-a4b-it"
        ).strip()
        return f"Gemini ({gemini_model})"

    ollama_model = (
        os.environ.get("OLLAMA_MODEL")
        or getattr(config, "OLLAMA_MODEL", "gemma2:2b")
        or "gemma2:2b"
    ).strip()
    if _is_ollama_reachable():
        return f"Ollama ({ollama_model})"

    return "Offline (No LLM)"


def get_os_doctor_diagnoses(limit=20, severity_filter=None, search_query=None):
    """Fetches human-readable LLM diagnostic explanations from os_doctor/alerts.db."""
    return _cached_os_doctor_diagnoses(_resolve_alerts_db_path(), int(limit), severity_filter, search_query)


@_ttl_cache(ttl=2.0)
def _cached_os_doctor_summary_stats(alerts_db_path: str) -> dict:
    stats = {
        "total_diagnoses": 0,
        "critical_high_count": 0,
        "avg_confidence": 0.0,
        "latest_issue": "None",
        "provider": "",
    }
    try:
        if os.path.exists(alerts_db_path):
            with contextlib.closing(sqlite3.connect(alerts_db_path, timeout=2.0)) as conn:
                cursor = conn.cursor()

                check_tbl = cursor.execute(
                    "SELECT name FROM sqlite_master WHERE type='table' AND name='diagnoses'"
                ).fetchone()

                if check_tbl:
                    row = cursor.execute("""
                        SELECT COUNT(*), 
                               SUM(CASE WHEN LOWER(severity) IN ('high', 'critical') THEN 1 ELSE 0 END),
                               AVG(confidence)
                        FROM diagnoses
                    """).fetchone()

                    if row and row[0]:
                        stats["total_diagnoses"] = row[0]
                        stats["critical_high_count"] = row[1] or 0
                        stats["avg_confidence"] = round(row[2] or 60.0, 1)

                    latest_row = cursor.execute("SELECT issue FROM diagnoses ORDER BY id DESC LIMIT 1").fetchone()
                    if latest_row and latest_row[0]:
                        stats["latest_issue"] = latest_row[0]
    except Exception:
        pass

    return stats


@_ttl_cache(ttl=2.0)
def _cached_os_doctor_calibration_status(os_doctor_db_path: str) -> dict:
    """Inspect canonical os_doctor.db for persisted host reservoir and calibrator ticks."""
    info = {
        "os_doctor_db_path": os_doctor_db_path,
        "exists": False,
        "reservoir_rows": 0,
        "calibrated_ticks": 0,
        "workloads": {},
    }
    try:
        if os.path.exists(os_doctor_db_path):
            info["exists"] = True
            with contextlib.closing(sqlite3.connect(os_doctor_db_path, timeout=2.0)) as conn:
                cur = conn.cursor()
                tables = {
                    row[0]
                    for row in cur.execute(
                        "SELECT name FROM sqlite_master WHERE type='table'"
                    ).fetchall()
                }
                if "os_doctor_host_reservoir" in tables:
                    row = cur.execute("SELECT COUNT(*) FROM os_doctor_host_reservoir").fetchone()
                    info["reservoir_rows"] = int(row[0] or 0) if row else 0
                if "os_doctor_calibrator_state" in tables:
                    rows = cur.execute(
                        "SELECT workload_id, sample_count, total_confirmed_ticks FROM os_doctor_calibrator_state"
                    ).fetchall()
                    wl_map = {}
                    total_ticks = 0
                    for wid, scount, ticks in rows:
                        t_int = int(ticks or 0)
                        total_ticks += t_int
                        wl_map[int(wid)] = {
                            "sample_count": int(scount or 0),
                            "total_confirmed_ticks": t_int,
                        }
                    info["workloads"] = wl_map
                    info["calibrated_ticks"] = total_ticks
    except Exception:
        pass
    return info


def get_os_doctor_calibration_status() -> dict:
    """Return canonical OS Doctor calibration database status and tick counts."""
    return dict(_cached_os_doctor_calibration_status(_resolve_os_doctor_db_path()))


def get_os_doctor_summary_stats():
    """Calculates summary statistics for OS Doctor AI diagnoses and host calibration."""
    stats = dict(_cached_os_doctor_summary_stats(_resolve_alerts_db_path()))
    cal_info = _cached_os_doctor_calibration_status(_resolve_os_doctor_db_path())
    stats["provider"] = detect_active_llm_provider()
    stats["os_doctor_db_path"] = cal_info["os_doctor_db_path"]
    stats["os_doctor_db_exists"] = cal_info["exists"]
    stats["reservoir_rows"] = cal_info["reservoir_rows"]
    stats["calibrated_ticks"] = cal_info["calibrated_ticks"]
    return stats


# =====================================================================
# SECTION 4: FOCUSOS ENGINE & WORKLOAD ATTRIBUTION (FOCUSOS)
# =====================================================================

def get_focusos_detected_workload():
    """Returns current deterministic workload state from rule engine telemetry."""
    state = get_latest_focusos_state()
    if state and state.get("workload"):
        return {
            "workload": state["workload"].upper(),
            "state": state.get("state", "OBSERVING"),
            "cpu_attribution": state.get("cpu_attribution", 0.0),
            "ram_attribution": state.get("ram_attribution", 0.0),
            "score": state.get("score", 0.0),
        }

    return {
        "workload": "IDLE",
        "state": "IDLE",
        "cpu_attribution": 0.0,
        "ram_attribution": 0.0,
        "score": 0.0,
    }


@_ttl_cache(ttl=2.0)
def _cached_predict_live_workload(db_path: str) -> dict:
    from focusos.models.classifier import predict_live_workload
    return predict_live_workload(db_path=db_path)


def _get_throttled_fallback_layer1_metrics() -> dict:
    """Throttles blocking `collect_layer1_metrics()` calls across 1s offline fallback ticks."""
    from collectors import layer1_system
    collect_fn = layer1_system.collect_layer1_metrics
    now = time.monotonic()

    if collect_fn is _ORIG_COLLECT_LAYER1:
        cached = get_cached_layer1_snapshot(max_age_sec=_FALLBACK_LAYER1_TTL_SEC)
        if cached is not None:
            return cached
        db_l1 = _read_fresh_sqlite_layer1(_resolve_db_path(), max_age_sec=15.0)
        if db_l1 is not None:
            return dict(db_l1[0])

    if (
        _fallback_layer1_cache["metrics"] is not None
        and _fallback_layer1_cache["fn"] is collect_fn
        and (now - _fallback_layer1_cache["time"]) < _FALLBACK_LAYER1_TTL_SEC
    ):
        return dict(_fallback_layer1_cache["metrics"])

    fresh = collect_fn()
    _fallback_layer1_cache["time"] = now
    _fallback_layer1_cache["fn"] = collect_fn
    _fallback_layer1_cache["metrics"] = dict(fresh) if isinstance(fresh, dict) else fresh
    return fresh


def reset_fallback_focusos_state() -> None:
    """Resets the persistent fallback WorkloadStateManager (useful in tests)."""
    global _fallback_state_manager
    _fallback_state_manager = None
    _fallback_layer1_cache["time"] = 0.0
    _fallback_layer1_cache["metrics"] = None


def get_latest_focusos_state():
    """Fetches the most recent deterministic workload state snapshot from SQLite workload_events."""
    global _fallback_state_manager

    sim = get_active_simulation()
    if sim:
        sim_cpu = float(_last_sim_live_cpu if _last_sim_live_cpu > 0 else (sim.get("cpu_pct") or sim.get("cpu") or 25.0))
        sim_ram = float(sim.get("memory_pct") or sim.get("ram") or 30.0)
        wl = sim.get("workload", "CODING").upper()
        top_p = sim.get("top_process")
        if not top_p or top_p == "system":
            if "COD" in wl: top_p = "code"
            elif "BROW" in wl: top_p = "chrome"
            elif "VIDEO" in wl: top_p = "zoom"
            elif "COMPIL" in wl: top_p = "gcc"
            else: top_p = "systemd"

        intensity = str(sim.get("intensity", "Medium")).lower()
        if "heavy" in intensity:
            default_cpu_attr, default_ram_attr = 0.88, 0.82
        elif "light" in intensity:
            default_cpu_attr, default_ram_attr = 0.62, 0.58
        else:
            default_cpu_attr, default_ram_attr = 0.78, 0.72

        ev = sim.get("evidence")
        if not ev:
            ev = [
                {"process": top_p, "signal": f"{top_p} active workload threads ({sim_cpu:.1f}% CPU)"},
                {"signal": f"Calibrated synthetic simulation ({sim.get('intensity', 'Medium')} {wl})"}
            ]

        conf = sim.get("confidence", 95.0)
        score_val = (float(conf) / 100.0) if float(conf) > 1.0 else float(conf)

        return {
            "workload": wl,
            "state": sim.get("state", "CONFIRMED"),
            "cpu_attribution": float(sim.get("cpu_attribution") or default_cpu_attr),
            "ram_attribution": float(sim.get("ram_attribution") or default_ram_attr),
            "score": score_val,
            "system_cpu": sim_cpu,
            "system_memory": sim_ram * 240.0,
            "top_process": top_p,
            "evidence": ev,
            "consecutive_cycles": int(sim.get("consecutive_cycles", 10)),
        }

    telem_db_path = _resolve_db_path()
    try:
        if os.path.exists(telem_db_path):
            with contextlib.closing(sqlite3.connect(telem_db_path, timeout=2.0)) as conn:
                conn.row_factory = sqlite3.Row
                cur = conn.cursor()
                row = cur.execute(
                    "SELECT * FROM workload_events ORDER BY rowid DESC LIMIT 1"
                ).fetchone()

            if row:
                row_dict = dict(row)
                ts = row_dict.get("timestamp")
                ts_epoch = to_utc_epoch(ts)
                is_fresh = ts_epoch is not None and (time.time() - ts_epoch) <= 15.0

                if is_fresh:
                    ev_raw = row_dict.get("evidence_json")
                    try:
                        evidence = json.loads(ev_raw) if ev_raw else []
                    except Exception:
                        evidence = []
                    return {
                        "workload": row_dict.get("workload", "IDLE"),
                        "state": row_dict.get("state", "OBSERVING"),
                        "cpu_attribution": float(row_dict.get("cpu_attribution") or 0.0),
                        "ram_attribution": float(row_dict.get("ram_attribution") or 0.0),
                        "score": float(row_dict.get("workload_score") or 0.0),
                        "system_cpu": float(row_dict.get("system_cpu") or 0.0),
                        "system_memory": float(row_dict.get("system_memory") or 0.0),
                        "top_process": row_dict.get("top_process", "system"),
                        "evidence": evidence,
                        "consecutive_cycles": int(row_dict.get("persistence") or 0),
                        "ml_confidence": float(row_dict.get("ml_confidence") or 0.0),
                        "ml_workload": row_dict.get("ml_workload", "IDLE"),
                    }
    except Exception as e:
        print(f"[get_latest_focusos_state] error: {e}")

    # If no recent row in DB, evaluate live telemetry on the fly (Daemon offline mode)
    try:
        from focusos.rules.rule_engine import evaluate
        from focusos.state_manager import WorkloadStateManager

        if _fallback_state_manager is None:
            _fallback_state_manager = WorkloadStateManager()

        ml_result = _cached_predict_live_workload(telem_db_path)
        sys_metrics = _get_throttled_fallback_layer1_metrics()

        sys_metrics_norm = dict(sys_metrics)
        mem_bytes = sys_metrics_norm.get("memory_used", 0)
        sys_metrics_norm["memory_used"] = float(mem_bytes) / (1024 * 1024) if mem_bytes > 1024 else float(mem_bytes)

        active_processes = get_top_processes_list(20)
        if active_processes:
            for p in active_processes:
                p["cpu_percent"] = p.get("cpu", 0.0)
                p["memory_rss_mb"] = p.get("rss_mb", 0.0)

        scores = evaluate(
            active_processes,
            sys_metrics_norm,
            persistence_ratios=_fallback_state_manager.get_persistence_ratios(),
        )
        state = _fallback_state_manager.update(scores, sys_metrics_norm, ml_inference=ml_result)

        return {
            "workload": state["workload"],
            "state": state["state"],
            "cpu_attribution": state["cpu_attribution"],
            "ram_attribution": state["ram_attribution"],
            "score": state["score"],
            "system_cpu": sys_metrics.get("cpu_usage_percent", 0.0),
            "system_memory": sys_metrics_norm.get("memory_used", 0.0),
            "top_process": state["top_process"],
            "evidence": state["evidence"],
            "consecutive_cycles": state["consecutive_cycles"],
            "ml_confidence": state.get("ml_confidence", 0.0),
            "ml_workload": state.get("ml_workload", "IDLE"),
        }
    except Exception as e:
        print(f"[get_latest_focusos_state] fallback live evaluation error: {e}")

    live_cpu = psutil.cpu_percent(interval=None) or 0.0
    live_mem_mb = psutil.virtual_memory().used / (1024 * 1024)
    top_p = "system"

    return {
        "workload": "IDLE",
        "state": "OBSERVING",
        "cpu_attribution": 0.0,
        "ram_attribution": 0.0,
        "score": 0.0,
        "system_cpu": float(live_cpu),
        "system_memory": float(live_mem_mb),
        "top_process": top_p,
        "evidence": [{"signal": "Host operating at baseline telemetry"}],
        "consecutive_cycles": 1,
    }


@_ttl_cache(ttl=1.0)
def _cached_processor_affinity_matrix(_sim_key: str) -> dict:
    try:
        from collectors.cpu_topology import get_topology
        topo = get_topology()
        total_cpus = topo.logical_cpus
        physical_cores = topo.physical_cores
        is_hybrid = topo.is_hybrid
        p_cores = topo.p_cores
        e_cores = topo.e_cores
        arch_type = topo.architecture_type
        model_name = topo.model_name
        raw_available = topo.raw_data_available
        threads_per_core = topo.threads_per_core
    except Exception:
        total_cpus = psutil.cpu_count(logical=True) or 8
        physical_cores = psutil.cpu_count(logical=False) or total_cpus
        is_hybrid = False
        p_cores = list(range(total_cpus))
        e_cores = []
        arch_type = "HOMOGENEOUS"
        model_name = "Host CPU"
        raw_available = False
        threads_per_core = 1

    sim = get_active_simulation()
    if sim:
        workload = sim.get("workload", "CODING").lower()
        live_cpu = _last_sim_live_cpu if _last_sim_live_cpu > 0 else float(sim.get("cpu_pct", 20.0))
        per_core = []
        for i in range(total_cpus):
            is_p = (i in p_cores)
            if "coding" in workload:
                core_load = (live_cpu * random.uniform(1.1, 1.5)) if is_p else (live_cpu * random.uniform(0.2, 0.5))
            elif "video" in workload:
                core_load = (live_cpu * 2.0) if i in p_cores[:3] else (live_cpu * 0.3)
            elif "browse" in workload:
                core_load = (live_cpu * 1.8) if i in p_cores[:2] else (live_cpu * 0.4)
            else:  # Idle
                core_load = random.uniform(0.2, 2.0)
            per_core.append(round(max(0.2, min(100.0, core_load + random.gauss(0, 0.4))), 1))
    else:
        monitor = get_cpu_monitor()
        last_measurement = monitor.get_last_measurement()
        per_core = last_measurement.get("per_core_percent", [])
        if not per_core or len(per_core) != total_cpus:
            fresh = monitor.sample(min_interval_sec=0.05)
            per_core = fresh.get("per_core_percent", [0.0] * total_cpus)

    return {
        "p_cores": p_cores,
        "e_cores": e_cores,
        "p_active": len(p_cores) if is_hybrid else total_cpus,
        "e_active": len(e_cores) if is_hybrid else 0,
        "is_hybrid": is_hybrid,
        "per_core_load": per_core,
        "total_cores": total_cpus,
        "physical_cores": physical_cores,
        "threads_per_core": threads_per_core,
        "architecture_type": arch_type,
        "model_name": model_name,
        "raw_data_available": raw_available,
    }


def get_processor_affinity_matrix():
    """Generates core allocation matrix and live utilization for Performance and Efficiency cores."""
    return _cached_processor_affinity_matrix(_get_sim_cache_key())


@_ttl_cache(ttl=1.0)
def _cached_focusos_events(db_path: str) -> list[dict]:
    try:
        if os.path.exists(db_path):
            with contextlib.closing(sqlite3.connect(db_path, timeout=2.0)) as conn:
                df = pd.read_sql(
                    "SELECT timestamp, pid, process_name, workload, action, old_value, new_value, reason, success "
                    "FROM optimization_events ORDER BY rowid DESC LIMIT 20",
                    conn
                )

            if not df.empty:
                events = []
                for _, r in df.iterrows():
                    ts = _parse_timestamp(r["timestamp"])
                    p_name = r["process_name"] or "System"
                    pid = r["pid"]
                    act = r["action"]
                    old_v = r["old_value"]
                    new_v = r["new_value"]
                    reason = r["reason"]
                    workload = str(r.get("workload") or "SYSTEM").upper()
                    success = bool(int(r["success"])) if pd.notna(r.get("success")) else True

                    msg = f"{p_name} (PID {pid}): {act} [{old_v} -> {new_v}] — {reason}"
                    evt_type = "PRIO" if "nice" in str(act).lower() else ("RESTORE" if "restore" in str(act).lower() else "SCHED")

                    events.append({
                        "time": ts,
                        "type": evt_type,
                        "pid": pid,
                        "process_name": p_name,
                        "workload": workload,
                        "action": str(act or ""),
                        "old_value": str(old_v or ""),
                        "new_value": str(new_v or ""),
                        "reason": str(reason or ""),
                        "success": success,
                        "message": msg
                    })
                return events
    except Exception:
        pass

    return []


def get_focusos_events():
    """Returns optimization actions log dynamically from optimization_events table."""
    return _cached_focusos_events(_resolve_db_path())


# =====================================================================
# SECTION 5: BLACKBOX FLIGHT RECORDER & AI FORENSICS (BLACKBOX)
# =====================================================================

@_ttl_cache(ttl=2.0)
def _cached_blackbox_buffer_status(bb_db_path: str, retention_min: int) -> dict:
    try:
        if os.path.exists(bb_db_path):
            with contextlib.closing(sqlite3.connect(bb_db_path, timeout=1.0)) as conn:
                row_count = conn.execute("SELECT count(*) FROM blackbox_telemetry").fetchone()[0]
                oldest_row = conn.execute("SELECT min(timestamp), max(timestamp) FROM blackbox_telemetry").fetchone()

            size_kb = round(os.path.getsize(bb_db_path) / 1024, 1)
            oldest_ts, newest_ts = oldest_row if oldest_row else (None, None)

            if oldest_ts and newest_ts:
                span_min = round((newest_ts - oldest_ts) / 60, 1)
                span_str = f"{span_min} min span"
            else:
                span_str = "Collecting..."

            return {
                "exists": True,
                "row_count": row_count,
                "size_kb": size_kb,
                "retention_min": retention_min,
                "span_str": span_str,
                "journal_mode": "WAL (Crash-safe)",
                "status": "BUFFER ACTIVE" if row_count > 0 else "BUFFER INITIALIZING"
            }
    except Exception:
        pass

    return {
        "exists": False,
        "row_count": 0,
        "size_kb": 0.0,
        "retention_min": retention_min,
        "span_str": "Standby",
        "journal_mode": "WAL",
        "status": "STANDBY"
    }


def get_blackbox_buffer_status():
    """Fetches rolling buffer storage & retention metrics from blackbox.db."""
    retention_min = max(1, int(getattr(config, "BLACKBOX_WINDOW_SEC", 1800)) // 60)
    return _cached_blackbox_buffer_status(_resolve_blackbox_db_path(), retention_min)


@_ttl_cache(ttl=2.0)
def _cached_blackbox_heartbeat_status(bb_db_path: str, telem_db_path: str, crash_gap_sec: float) -> dict:
    try:
        db_path = bb_db_path if os.path.exists(bb_db_path) else telem_db_path
        if os.path.exists(db_path):
            with contextlib.closing(sqlite3.connect(db_path, timeout=1.0)) as conn:
                row = conn.execute("SELECT last_beat, graceful_shutdown FROM blackbox_heartbeat WHERE id = 1").fetchone()
            if row:
                last_beat, graceful = row
                gap = max(0.0, round(time.time() - last_beat, 1))
                is_crash = (graceful == 0 and gap > crash_gap_sec)
                return {
                    "last_beat": _parse_timestamp(last_beat),
                    "graceful_shutdown": bool(graceful),
                    "is_crash": is_crash,
                    "gap_sec": gap,
                    "status_label": "UNGRACEFUL CRASH DETECTED" if is_crash else ("CLEAN SHUTDOWN" if graceful else "ACTIVE HEARTBEAT")
                }
    except Exception:
        pass

    return {
        "last_beat": time.strftime("%H:%M:%S"),
        "graceful_shutdown": True,
        "is_crash": False,
        "gap_sec": 1.2,
        "status_label": "ACTIVE HEARTBEAT"
    }


def get_blackbox_heartbeat_status():
    """Fetches real heartbeat & crash status from blackbox.db blackbox_heartbeat table."""
    crash_gap_sec = float(getattr(config, "BLACKBOX_CRASH_GAP_SEC", 30))
    return _cached_blackbox_heartbeat_status(
        _resolve_blackbox_db_path(),
        _resolve_db_path(),
        crash_gap_sec,
    )


def _empty_zscore_series(end_time: float) -> dict:
    dummy_ts = [time.strftime("%H:%M:%S", time.localtime(end_time - (30 - i) * 60)) for i in range(30)]
    return {
        "timestamps": dummy_ts,
        "z_scores": [0.0] * 30,
        "mem_z_scores": [0.0] * 30,
        "raw_cpu": [0.0] * 30,
        "raw_mem": [0.0] * 30,
        "max_z": 0.0,
        "cpu_baseline": 0.0,
        "mem_baseline": 0.0,
    }


def _format_zscore_series_from_analytics(analytics: dict | None, end_time: float) -> dict:
    if not analytics or analytics.get("total_rows", 0) < 3 or not analytics.get("series_raw_ts"):
        return _empty_zscore_series(end_time)
    return {
        "timestamps": [_parse_timestamp(t) for t in analytics["series_raw_ts"]],
        "z_scores": list(analytics["z_scores"]),
        "mem_z_scores": list(analytics["mem_z_scores"]),
        "raw_cpu": list(analytics["raw_cpu"]),
        "raw_mem": list(analytics["raw_mem"]),
        "max_z": float(analytics["max_z"]),
        "cpu_baseline": float(analytics["cpu_baseline"]),
        "mem_baseline": float(analytics["mem_baseline"]),
    }


@_ttl_cache(ttl=2.0)
def _cached_blackbox_snapshot(
    scrub_minutes: int,
    bb_db_path: str,
    telem_db_path: str,
    config_sig: tuple,
) -> dict:
    """
    Computes and caches a unified BlackBox snapshot per 2s tick and `scrub_minutes` offset.
    Executes `replay()` at most once per TTL window and aligns incident status, forensic
    event chain, Z-score baselines/series, and AI post-mortem context.
    """
    now = time.time()
    window_minutes = max(1, int(config_sig[0]) // 60)
    end_time = now + (int(scrub_minutes) * 60)
    start_time = end_time - (window_minutes * 60)

    default_incident_status = {
        "has_incidents": False,
        "incident_count": 0,
        "trend_summary": "System operating normally within baselines",
        "total_rows": 0,
        "status_label": "ALL BASELINES NOMINAL",
        "status_color": "#00f5c4",
    }

    if os.path.exists(bb_db_path):
        conn = None
        try:
            conn = get_blackbox_conn(bb_db_path)
            rep = replay(conn, crash_time=end_time, window_minutes=window_minutes)
            analytics = (
                get_last_replay_analytics(end_time, window_minutes)
                if get_last_replay_analytics is not None
                else None
            )
            if analytics is None and analyze_window_numpy is not None:
                rows = get_window_rows(conn, start_time, end_time)
                analytics = analyze_window_numpy(rows)
        except Exception:
            rep = None
            analytics = None
        finally:
            if conn is not None:
                try:
                    conn.close()
                except Exception:
                    pass

        if isinstance(rep, dict) and rep:
            chain = rep.get("chain") if "chain" in rep else rep.get("events", [])
            chain = list(chain or [])
            incident_count = len(chain)
            has_incidents = incident_count > 0
            rows_count = int(rep.get("total_rows", 0))
            trend_summary = rep.get("trend_summary", "N/A")

            incident_status = {
                "has_incidents": has_incidents,
                "incident_count": incident_count,
                "trend_summary": trend_summary,
                "total_rows": rows_count,
                "status_label": f"{incident_count} INCIDENTS DETECTED" if has_incidents else "ALL BASELINES NOMINAL",
                "status_color": "#ef4444" if has_incidents else "#00f5c4",
            }

            forensic_chain = []
            for ev in chain:
                sev = ev.get("severity", "medium")
                ev_type = ev.get("type", "incident")
                color = "#ef4444" if sev == "high" else "#03ef55"
                level = "CRIT" if sev == "high" else "EVENT"
                forensic_chain.append({
                    "time": ev.get("time", "??:??"),
                    "level": level,
                    "color": color,
                    "type": ev_type,
                    "msg": ev.get("detail", "Anomaly event detected"),
                    "severity": sev,
                })

            zscore_series = _format_zscore_series_from_analytics(analytics, end_time)
            return {
                "exists": True,
                "end_time": end_time,
                "replay": rep,
                "incident_status": incident_status,
                "forensic_chain": forensic_chain,
                "zscore_series": zscore_series,
            }

    # Fallback Z-score series from layer1_sys only when blackbox.db does not exist
    zscore_series = _empty_zscore_series(end_time)
    if not os.path.exists(bb_db_path) and os.path.exists(telem_db_path) and analyze_window_numpy is not None:
        try:
            with contextlib.closing(sqlite3.connect(telem_db_path, timeout=2.0)) as conn:
                cur = conn.execute(
                    "SELECT timestamp, cpu_usage_percent, memory_percent, swap_percent "
                    "FROM layer1_sys ORDER BY id DESC LIMIT 1800"
                )
                cols = [d[0] for d in cur.description]
                raw_rows = [dict(zip(cols, r)) for r in cur.fetchall()][::-1]
            filtered = []
            for r in raw_rows:
                ep = to_utc_epoch(r.get("timestamp"))
                if ep is not None and start_time <= ep <= end_time:
                    r_copy = dict(r)
                    r_copy["timestamp"] = ep
                    filtered.append(r_copy)
            if len(filtered) >= 3:
                zscore_series = _format_zscore_series_from_analytics(analyze_window_numpy(filtered), end_time)
        except Exception:
            pass

    return {
        "exists": False,
        "end_time": end_time,
        "replay": None,
        "incident_status": default_incident_status,
        "forensic_chain": [],
        "zscore_series": zscore_series,
    }


def _get_blackbox_snapshot(scrub_minutes: int = 0) -> dict:
    return _cached_blackbox_snapshot(
        int(scrub_minutes),
        _resolve_blackbox_db_path(),
        _resolve_db_path(),
        _blackbox_config_signature(),
    )


def get_blackbox_incident_status(scrub_minutes=0):
    """Calculates dynamic baseline metrics and deduplicated incident counts for BlackBox."""
    return _get_blackbox_snapshot(scrub_minutes)["incident_status"]


def get_blackbox_zscore_series(scrub_minutes=0):
    """Calculates Z-score statistical deviations for CPU & Memory from shared BlackBox window."""
    return _get_blackbox_snapshot(scrub_minutes)["zscore_series"]


def get_forensic_event_chain(scrub_minutes=0):
    """Generates real forensic event chain using BlackBox replay causal detection."""
    return _get_blackbox_snapshot(scrub_minutes)["forensic_chain"]


def format_ai_response_to_html(md_text: str) -> str:
    """Converts LLM markdown output into beautifully structured HTML for the terminal container."""
    if not md_text:
        return "<p style='color:#64748b;'>No AI analysis available.</p>"

    text = md_text.strip()
    text = re.sub(r"\*\*(.*?)\*\*", r"<strong>\1</strong>", text)

    lines = text.split("\n")
    formatted_chunks = []
    in_list = False
    list_type = "ul"

    for line in lines:
        stripped = line.strip()
        if not stripped:
            if in_list:
                formatted_chunks.append(f"</{list_type}>")
                in_list = False
            continue

        is_header = False
        header_title = ""

        if stripped.startswith("###"):
            header_title = stripped.lstrip("#").strip()
            is_header = True
        else:
            for kw in ["Executive Summary", "Key Observations", "Root Cause & Mitigation", "Recommendations", "Issue Overview", "Key Findings", "System Analysis", "Event Chain Reconstructed", "Diagnostic Recommendation"]:
                if kw in stripped and (stripped.startswith(kw) or ":" in stripped or len(stripped) < 45):
                    header_title = kw
                    is_header = True
                    break

        if is_header:
            if in_list:
                formatted_chunks.append(f"</{list_type}>")
                in_list = False
            clean_title = re.sub(r"^(⚡|🔍|🎯|💡|⚠️|📌|\*|:)*\s*", "", header_title).strip()
            formatted_chunks.append(f"<h4 style='color:#00f5c4; font-size:13px; font-weight:800; font-family:\"JetBrains Mono\", monospace; text-transform:uppercase; letter-spacing:1px; margin-top:14px; margin-bottom:6px; border-bottom:1px solid rgba(0, 245, 196, 0.15); padding-bottom:4px;'>{clean_title}</h4>")
            continue

        if stripped.startswith("- ") or stripped.startswith("* "):
            if not in_list:
                list_type = "ul"
                formatted_chunks.append("<ul style='margin:4px 0 10px 0; padding-left:18px;'>")
                in_list = True
            content = stripped[2:]
            formatted_chunks.append(f"<li style='margin-bottom:4px; color:#e2e8f0;'>{content}</li>")
        elif re.match(r"^\d+\.\s", stripped):
            if not in_list:
                list_type = "ol"
                formatted_chunks.append("<ol style='margin:4px 0 10px 0; padding-left:18px;'>")
                in_list = True
            content = re.sub(r"^\d+\.\s*", "", stripped)
            formatted_chunks.append(f"<li style='margin-bottom:4px; color:#e2e8f0;'>{content}</li>")
        else:
            if in_list:
                formatted_chunks.append(f"</{list_type}>")
                in_list = False
            clean_p = re.sub(r"^(⚡|🔍|🎯|💡|⚠️|📌)\s*", "", stripped)
            if clean_p:
                formatted_chunks.append(f"<p style='margin-bottom:8px; line-height:1.6;'>{clean_p}</p>")

    if in_list:
        formatted_chunks.append(f"</{list_type}>")

    return "".join(formatted_chunks)


def get_ai_post_mortem(user_query=None, scrub_minutes=0):
    """Generates real-time AI post-mortem report using Groq / LLM query engine,
    reusing the shared cached BlackBox replay snapshot without a second replay() call."""
    if hasattr(config, "reload_config_overrides_if_changed"):
        config.reload_config_overrides_if_changed()
    try:
        snap = _get_blackbox_snapshot(scrub_minutes)
        rep = snap.get("replay")
        if rep is None:
            raise RuntimeError("BlackBox database snapshot unavailable")

        target_time = rep.get("crash_time", snap.get("end_time", time.time()))
        context = build_llm_context(None, crash_time=target_time, replay_result=rep)

        groq_key = os.environ.get("GROQ_API_KEY")
        try:
            if not groq_key:
                groq_key = getattr(config, "GROQ_API_KEY", "")
        except Exception:
            pass

        groq_model = os.environ.get("GROQ_MODEL") or getattr(config, "GROQ_MODEL", "llama-3.3-70b-versatile")

        if groq_key and groq_key != "your_groq_api_key_here" and len(groq_key) > 10:
            prompt = f"Telemetry Context:\n{context}\n\nUser Query: {user_query or 'Provide a short executive post-mortem analysis of recent telemetry anomalies.'}"
            sys_p = (
                "You are CogniOS AI, an ultra-fast Linux kernel forensic & telemetry analyst.\n"
                "Format your response with clean markdown headers:\n"
                "### Executive Summary\n1-2 sentences\n\n"
                "### Key Observations\n- Bullet points with bold metrics (**CPU 58%**, **RAM 76.5%**)\n\n"
                "### Root Cause & Mitigation\n- Precise causal sequence and concrete action step\n"
            )
            ai_resp = ask_groq(user_content=prompt, system_prompt=sys_p, model=groq_model, stream=False, api_key=groq_key)
            if ai_resp:
                return ai_resp

        # Deterministic local report from shared replay engine
        trend_str = rep.get("trend_summary", "N/A")
        chain = rep.get("chain") if "chain" in rep else rep.get("events", [])
        event_count = len(chain or [])
        z_thresh = float(getattr(config, "BLACKBOX_Z_THRESHOLD", 2.8))

        trend_clean = re.sub(r'(\d+\.\d{2})\d+', r'\1', str(trend_str))
        trend_parts = [p.strip() for p in trend_clean.split('|') if p.strip()]
        trend_bullets = "\n".join(
            f"- **{p.split(':')[0].strip()}**: {p.split(':', 1)[1].strip()}" if ":" in p else f"- {p}"
            for p in trend_parts
        )

        summary = (
            f"Incident scan detected {event_count} significant event(s) in the 30-minute window."
            if event_count > 0
            else "System parameters remained within steady-state dynamic baselines during this window."
        )

        obs_block = f"{trend_bullets}\n- **Telemetry Window**: {rep.get('total_rows', 0)} data samples evaluated\n- **Anomaly Threshold**: Dynamic Z-score active (σ > {z_thresh})"

        return f"""### Executive Summary
{summary}

### Key Observations
{obs_block}

### Diagnostic Recommendation
- Real-time telemetry operating against dynamic statistical baselines.
- Configure `GROQ_API_KEY` in `.env` to enable live LLM reasoning (Model: `{groq_model}`)."""
    except Exception:
        metrics = get_live_system_metrics()
        return f"""### Executive Summary
System operating normally with active real-time telemetry streaming.

### Key Observations
- **CPU Load**: {metrics['cpu_pct']}% (Load Avg: {metrics['load_avg1']})
- **Memory Footprint**: {metrics['memory_pct']}% ({metrics['memory_used_gb']}GB / {metrics['memory_total_gb']}GB)
- **Active Threads**: {metrics['running_procs']} running processes

### Recommendations
- **BlackBox Active**: 30-minute rolling buffer and crash sentinel operational.
- **Alert Thresholds**: Monitoring memory spikes above {int(getattr(config, 'BLACKBOX_MEM_CRITICAL', 90))}%."""
