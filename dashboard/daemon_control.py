"""Dashboard controls for locating, starting, and stopping the CogniOS daemon."""

from __future__ import annotations

import json
import os
import signal
import subprocess
import time

import psutil

from dashboard import sqlite_queries


def status(base_dir: str, telemetry_db: str, blackbox_db: str, os_doctor_db: str, now: float) -> dict:
    daemon_pid, start_time = None, None
    pid_file = os.path.join(base_dir, ".cognios_daemon.pid")
    if os.path.exists(pid_file):
        try:
            with open(pid_file, encoding="utf-8") as handle:
                process_data = json.load(handle)
            candidate = process_data.get("pid")
            if candidate and psutil.pid_exists(candidate):
                daemon_pid, start_time = candidate, process_data.get("start_time")
        except (OSError, TypeError, ValueError):
            pass

    if daemon_pid is None:
        for process in psutil.process_iter(["pid", "name", "cmdline", "create_time"]):
            try:
                command = " ".join(process.info.get("cmdline") or [])
                if "cognios_as_daemon.py" in command or process.info.get("name") == "cognios-daemon":
                    daemon_pid, start_time = process.info["pid"], process.info.get("create_time")
                    break
            except (psutil.NoSuchProcess, psutil.AccessDenied):
                pass

    is_running = daemon_pid is not None
    if not is_running:
        last_beat = sqlite_queries.probe_blackbox_heartbeat(blackbox_db)
        if last_beat and now - last_beat < 8.0:
            is_running, start_time = True, start_time or last_beat

    database = telemetry_db if os.path.exists(telemetry_db) else (blackbox_db if os.path.exists(blackbox_db) else None)
    probe = sqlite_queries.probe_sqlite_wal_latency(database)
    latency_ms, wal_mode = (probe[0], probe[1] == "WAL") if probe is not None else (0, False)
    uptime = "Stopped"
    if is_running and start_time:
        days, remainder = divmod(max(0, now - start_time), 86400)
        hours, remainder = divmod(remainder, 3600)
        minutes, seconds = divmod(remainder, 60)
        if days:
            uptime = f"{int(days)}d {int(hours)}h {int(minutes)}m"
        elif hours:
            uptime = f"{int(hours)}h {int(minutes)}m {int(seconds)}s"
        elif minutes:
            uptime = f"{int(minutes)}m {int(seconds)}s"
        else:
            uptime = f"{int(seconds)}s"
    elif is_running:
        uptime = "Active"
    return {
        "is_running": is_running,
        "pid": daemon_pid,
        "db_mode": "WAL" if wal_mode else "DELETE",
        "uptime_str": uptime,
        "latency_ms": latency_ms if is_running else 0,
        "os_doctor_db_path": os_doctor_db,
        "os_doctor_db_exists": os.path.exists(os_doctor_db),
    }


def start(base_dir: str, python_executable: str) -> tuple[bool, str]:
    try:
        with open(os.path.join(base_dir, "telemetry_daemon.log"), "a", encoding="utf-8") as log_handle:
            process = subprocess.Popen(
                [python_executable, os.path.join(base_dir, "cognios_as_daemon.py")],
                stdout=log_handle,
                stderr=log_handle,
                cwd=base_dir,
                start_new_session=True,
            )
        time.sleep(0.5)
        return True, f"Daemon started (PID {process.pid})."
    except OSError as exc:
        return False, str(exc)


def stop(base_dir: str) -> tuple[bool, str]:
    killed = 0
    pid_file = os.path.join(base_dir, ".cognios_daemon.pid")
    if os.path.exists(pid_file):
        try:
            with open(pid_file, encoding="utf-8") as handle:
                pid = json.load(handle).get("pid")
            if pid and psutil.pid_exists(pid):
                os.kill(pid, signal.SIGTERM)
                killed += 1
            os.remove(pid_file)
        except (OSError, TypeError, ValueError):
            pass
    for process in psutil.process_iter(["name", "cmdline"]):
        try:
            command = " ".join(process.info.get("cmdline") or [])
            if "cognios_as_daemon.py" in command or process.info.get("name") == "cognios-daemon":
                process.terminate()
                killed += 1
        except (psutil.NoSuchProcess, psutil.AccessDenied):
            pass
    return True, f"Stopped {killed} daemon process(es)."
