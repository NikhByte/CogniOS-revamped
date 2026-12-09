"""Pure conversion helpers for dashboard telemetry snapshots."""

from __future__ import annotations

import psutil

from dashboard import sqlite_queries
from utils.helpers import to_utc_epoch


def read_fresh_layer1(db_path: str, now: float, max_age_sec: float = 15.0):
    pair = sqlite_queries.fetch_latest_layer1_pair(db_path)
    if pair is None:
        return None
    latest, previous = pair
    latest_epoch = to_utc_epoch(latest.get("timestamp"))
    if latest_epoch is None or now - latest_epoch > max_age_sec:
        return None

    cpu_pct = float(latest.get("cpu_usage_percent") or 0.0)
    user_pct = system_pct = 0.0
    idle_pct = round(max(0.0, min(100.0, 100.0 - cpu_pct)), 2)
    sample_interval, net_in_mbps, net_out_mbps = 1.0, None, None
    if previous is not None:
        previous_epoch = to_utc_epoch(previous.get("timestamp"))
        elapsed = latest_epoch - previous_epoch if previous_epoch is not None and latest_epoch > previous_epoch else 0.0
        if 0.0 < elapsed <= 10.0:
            sample_interval = round(elapsed, 3)
            counters = (
                previous.get("cpu_user_time"), latest.get("cpu_user_time"),
                previous.get("cpu_system_time"), latest.get("cpu_system_time"),
                previous.get("cpu_idle_time"), latest.get("cpu_idle_time"),
            )
            if None not in counters:
                user_delta = max(0.0, float(counters[1]) - float(counters[0]))
                system_delta = max(0.0, float(counters[3]) - float(counters[2]))
                idle_delta = max(0.0, float(counters[5]) - float(counters[4]))
                io_before, io_after = previous.get("cpu_iowait_time"), latest.get("cpu_iowait_time")
                io_delta = max(0.0, float(io_after) - float(io_before)) if None not in (io_before, io_after) else 0.0
                total_delta = user_delta + system_delta + idle_delta + io_delta
                if total_delta > 0.0:
                    user_pct = round(user_delta / total_delta * 100.0, 2)
                    system_pct = round(system_delta / total_delta * 100.0, 2)
            received = previous.get("net_bytes_recv"), latest.get("net_bytes_recv")
            sent = previous.get("net_bytes_sent"), latest.get("net_bytes_sent")
            if None not in received + sent:
                net_in_mbps = max(0.0, round((float(received[1]) - float(received[0])) * 8.0 / (1_000_000.0 * elapsed), 2))
                net_out_mbps = max(0.0, round((float(sent[1]) - float(sent[0])) * 8.0 / (1_000_000.0 * elapsed), 2))

    memory_used, memory_available = latest.get("memory_used"), latest.get("memory_available")
    metrics = {
        "timestamp": latest.get("timestamp"),
        "cpu_usage_percent": cpu_pct,
        "cpu_sample_valid": True,
        "cpu_sample_interval": sample_interval,
        "cpu_iowait_percent": float(latest.get("cpu_iowait_percent") or 0.0),
        "memory_percent": float(latest.get("memory_percent") or 0.0),
        "memory_used": int(memory_used or 0),
        "memory_available": int(memory_available or 0),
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
        "memory_total": int(memory_used) + int(memory_available) if None not in (memory_used, memory_available) else None,
        "user_percent": user_pct,
        "system_percent": system_pct,
        "idle_percent": idle_pct,
        "net_in_mbps": net_in_mbps,
        "net_out_mbps": net_out_mbps,
    }
    return metrics, meta


def build_live_metrics(metrics: dict, meta: dict, timestamp_formatter, network_interface: str) -> tuple[dict, dict]:
    cpu_pct = float(metrics.get("cpu_usage_percent") or 0.0)
    memory_pct = float(metrics.get("memory_percent") or 0.0)
    memory_used = float(metrics.get("memory_used") or 0.0)
    memory_total = meta.get("memory_total") or memory_used + float(metrics.get("memory_available") or 0.0)
    disk_read = round(max(0.0, float(metrics.get("disk_read") or 0.0)), 1)
    disk_write = round(max(0.0, float(metrics.get("disk_write") or 0.0)), 1)
    net_in, net_out = meta.get("net_in_mbps"), meta.get("net_out_mbps")
    if net_in is None or net_out is None:
        total_mbps = max(0.0, round(float(metrics.get("net_rate_mb_s") or 0.0) * 8.0 * (1024 * 1024 / 1_000_000.0), 2))
        net_in = round(total_mbps * 0.5, 2) if net_in is None else float(net_in)
        net_out = round(total_mbps * 0.5, 2) if net_out is None else float(net_out)
    timestamp = timestamp_formatter(metrics.get("timestamp"))
    history_row = {"timestamp": timestamp, "cpu": cpu_pct, "ram": memory_pct, "disk_read": disk_read, "disk_write": disk_write}
    idle_pct = meta.get("idle_percent")
    if idle_pct is None:
        idle_pct = round(max(0.0, min(100.0, 100.0 - cpu_pct)), 2)
    total_processes = int(metrics.get("total_processes") or 0)
    return {
        "timestamp": timestamp,
        "cpu_pct": cpu_pct,
        "cpu_sample_valid": bool(metrics.get("cpu_sample_valid", True)),
        "cpu_sample_interval": float(metrics.get("cpu_sample_interval") or 0.0),
        "cpu_user_pct": float(meta.get("user_percent") or 0.0),
        "cpu_sys_pct": float(meta.get("system_percent") or 0.0),
        "cpu_idle_pct": float(idle_pct),
        "cpu_iowait_pct": round(float(metrics.get("cpu_iowait_percent") or 0.0), 2),
        "memory_pct": memory_pct,
        "memory_used_gb": round(memory_used / (1024**3), 2),
        "memory_total_gb": round(float(memory_total) / (1024**3), 1) if memory_total else 0.0,
        "load_avg1": round(float(metrics.get("load_avg1") or 0.0), 2),
        "load_avg5": round(float(metrics.get("load_avg5") or 0.0), 2),
        "load_avg15": round(float(metrics.get("load_avg15") or 0.0), 2),
        "disk_read_mb": disk_read,
        "disk_write_mb": disk_write,
        "net_in_mb": float(net_in),
        "net_out_mb": float(net_out),
        "total_procs": total_processes,
        "running_procs": int(metrics.get("running_processes") or total_processes),
        "net_interface": network_interface,
    }, history_row


def read_fresh_processes(db_path: str, now: float, byte_formatter, max_age_sec: float = 15.0):
    row = sqlite_queries.fetch_latest_layer2_row(db_path)
    timestamp = to_utc_epoch(row.get("timestamp")) if row else None
    if not row or timestamp is None or now - timestamp > max_age_sec:
        return None
    by_pid = {}
    for prefix in ("cpu", "ram"):
        for index in range(1, 6):
            pid, name = row.get(f"{prefix}_{index}_pid"), row.get(f"{prefix}_{index}_name") or ""
            if pid is None or (int(pid) <= 0 and not name):
                continue
            pid = int(pid)
            item = by_pid.setdefault(pid, {
                "pid": pid, "ppid": row.get(f"{prefix}_{index}_ppid") or 0,
                "name": str(name or f"proc_{pid}"), "status": str(row.get(f"{prefix}_{index}_status") or "running"),
                "cpu_peak": 0.0, "ram_peak": None, "open_fds": 0,
            })
            if prefix == "cpu":
                item["cpu_peak"] = max(item["cpu_peak"], float(row.get(f"cpu_{index}_cpu_peak") or 0.0))
            else:
                item["ram_peak"] = float(row.get(f"ram_{index}_peak") or 0.0)
                item["open_fds"] = int(float(row.get(f"ram_{index}_open_fds") or 0))
    if not by_pid:
        return None
    total_ram, core_count = psutil.virtual_memory().total or 1, psutil.cpu_count() or 1
    results = []
    for pid, item in by_pid.items():
        rss_mb, nice, thread_count = item["ram_peak"], 0, 1
        try:
            process = psutil.Process(pid)
            with process.oneshot():
                if process.name() == item["name"]:
                    rss_mb = rss_mb if rss_mb is not None else round(process.memory_info().rss / (1024**2), 2)
                    try:
                        nice = process.nice()
                        thread_count = process.num_threads()
                    except (psutil.AccessDenied, AttributeError):
                        pass
        except (psutil.NoSuchProcess, psutil.AccessDenied, psutil.ZombieProcess, OSError):
            pass
        rss_mb = round(float(rss_mb or 0.0), 2)
        rss_bytes = int(round(rss_mb * 1024**2))
        cpu_pct = round(float(item["cpu_peak"] or 0.0), 1)
        results.append({
            "pid": pid, "ppid": item["ppid"], "name": item["name"], "cpu": cpu_pct,
            "cpu_percent": cpu_pct, "cpu_normalized": round(cpu_pct / core_count, 2),
            "ram": round(rss_bytes / total_ram * 100.0, 2), "memory_percent": round(rss_bytes / total_ram * 100.0, 2),
            "rss_bytes": rss_bytes, "rss_mb": rss_mb, "memory_rss_mb": rss_mb,
            "rss_human": byte_formatter(rss_bytes), "status": item["status"], "nice": nice,
            "affinity": list(range(core_count)), "num_threads": thread_count,
            "open_fds": item["open_fds"], "is_valid": True,
        })
    return results
