"""Per-cgroup disk I/O rates for the current user's processes.

Reads ``/proc/<pid>/io`` (``read_bytes`` + ``write_bytes``) for every process the
user owns and sums the change since the previous sample per cgroup. Only used
while FocusOS sees I/O pressure, so the /proc scan does not run when the disk is calm.
"""
from __future__ import annotations

import os

from focusos.pressure import owned_by_current_user, read_cgroup_path

_MB = 1024 * 1024


def _io_bytes(pid: str, proc_root: str) -> int | None:
    try:
        with open(f"{proc_root}/{pid}/io", "rb") as fh:
            total = 0
            for line in fh:
                if line.startswith(b"read_bytes:") or line.startswith(b"write_bytes:"):
                    total += int(line.split()[1])
        return total
    except (OSError, ValueError, IndexError):
        return None


class CgroupIoMeter:
    def __init__(self, proc_root: str = "/proc", cgroup_of=None, is_mine=None):
        self._root = proc_root
        self._cgroup_of = cgroup_of or (lambda pid: read_cgroup_path(pid, proc_root))
        self._is_mine = is_mine or (lambda pid: owned_by_current_user(pid, proc_root))
        self._last: dict[str, int] = {}
        self._last_ts: float | None = None

    def reset(self) -> None:
        self._last = {}
        self._last_ts = None

    def sample(self, now: float) -> dict[str, float]:
        """MB/s per cgroup since the previous call ({} on the first call)."""
        current: dict[str, int] = {}
        try:
            entries = os.listdir(self._root)
        except OSError:
            return {}
        own = str(os.getpid())
        for pid in entries:
            if not pid.isdigit() or pid == own or not self._is_mine(int(pid)):
                continue
            total = _io_bytes(pid, self._root)
            if total is not None:
                current[pid] = total

        rates: dict[str, float] = {}
        dt = (now - self._last_ts) if self._last_ts is not None else 0.0
        if dt > 0:
            for pid, total in current.items():
                before = self._last.get(pid)
                if before is None or total < before:
                    continue
                delta = total - before
                if delta <= 0:
                    continue
                path = self._cgroup_of(int(pid))
                if path is None:
                    continue
                rates[path] = rates.get(path, 0.0) + delta / dt / _MB
        self._last = current
        self._last_ts = now
        return rates
