"""Find the process doing the most disk I/O right now (used only when an I/O alert fires)."""

from __future__ import annotations

import os
import time


def _read_io_bytes(pid: str, root: str = "/proc") -> int | None:
    try:
        with open(f"{root}/{pid}/io", "rb") as fh:
            read = write = 0
            for line in fh:
                if line.startswith(b"read_bytes:"):
                    read = int(line.split()[1])
                elif line.startswith(b"write_bytes:"):
                    write = int(line.split()[1])
        return read + write
    except (OSError, ValueError, IndexError):
        return None


def _comm(pid: str, root: str = "/proc") -> str:
    try:
        with open(f"{root}/{pid}/comm", encoding="utf-8", errors="replace") as fh:
            return fh.read().strip()
    except OSError:
        return "?"


def sample_top_io_process(window_sec: float = 1.0, proc_root: str = "/proc", min_bytes_per_sec: float = 64 * 1024):
    """Return {'pid','name','value'} (bytes per second) for the top disk reader/writer, or None."""
    own = os.getpid()
    first = {}
    for entry in os.listdir(proc_root):
        if entry.isdigit() and int(entry) != own:
            total = _read_io_bytes(entry, proc_root)
            if total is not None:
                first[entry] = total
    time.sleep(window_sec)
    best = None
    for pid, before in first.items():
        after = _read_io_bytes(pid, proc_root)
        if after is None:
            continue
        rate = (after - before) / window_sec
        if rate >= min_bytes_per_sec and (best is None or rate > best[1]):
            best = (pid, rate)
    if best is None:
        return None
    return {"pid": int(best[0]), "name": _comm(best[0], proc_root), "value": round(best[1] / (1024 * 1024), 2)}


def _cpu_ticks(pid: str, root: str = "/proc") -> int | None:
    try:
        with open(f"{root}/{pid}/stat", "rb") as fh:
            data = fh.read()
        fields = data[data.rindex(b")") + 2:].split()
        return int(fields[11]) + int(fields[12])  # utime + stime
    except (OSError, ValueError, IndexError):
        return None


def sample_top_cpu_group(window_sec: float = 1.0, proc_root: str = "/proc", min_percent: float = 5.0):
    """Return {'pid','name','value','count'} for the process name using the most CPU right now.

    Processes with the same name are added together, so 16 copies of one job at 100% each
    beat a single app at 150%. ``value`` is percent of one core, ``pid`` the busiest copy."""
    own = os.getpid()
    clk = os.sysconf("SC_CLK_TCK") if hasattr(os, "sysconf") else 100
    first = {}
    for entry in os.listdir(proc_root):
        if entry.isdigit() and int(entry) != own:
            ticks = _cpu_ticks(entry, proc_root)
            if ticks is not None:
                first[entry] = ticks
    time.sleep(window_sec)
    groups: dict[str, list] = {}
    for pid, before in first.items():
        after = _cpu_ticks(pid, proc_root)
        if after is None or after < before:
            continue
        pct = 100.0 * (after - before) / clk / window_sec
        if pct <= 0:
            continue
        name = _comm(pid, proc_root)
        group = groups.setdefault(name, [0.0, 0, pid, 0.0])
        group[0] += pct
        group[1] += 1
        if pct > group[3]:
            group[2], group[3] = pid, pct
    if not groups:
        return None
    name, (total, count, top_pid, _top) = max(groups.items(), key=lambda kv: kv[1][0])
    if total < min_percent:
        return None
    return {"pid": int(top_pid), "name": name, "value": round(total, 1), "count": count}
