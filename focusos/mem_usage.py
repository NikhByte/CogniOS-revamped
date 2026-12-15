"""Memory used per cgroup for the current user's processes.

Reads ``memory.current`` of each cgroup that holds one of the user's processes
(falls back to summing process RSS where the memory controller is not available).
Only used while FocusOS sees memory pressure, so the /proc scan does not run
when memory is fine.
"""
from __future__ import annotations

import os

from focusos.pressure import owned_by_current_user, read_cgroup_path

_MB = 1024 * 1024
_PAGE = os.sysconf("SC_PAGE_SIZE") if hasattr(os, "sysconf") else 4096


def _rss_bytes(pid: str, proc_root: str) -> int:
    try:
        with open(f"{proc_root}/{pid}/statm", encoding="ascii") as fh:
            return int(fh.read().split()[1]) * _PAGE
    except (OSError, ValueError, IndexError):
        return 0


class CgroupMemMeter:
    def __init__(self, proc_root: str = "/proc", sysfs_root: str = "/sys/fs/cgroup", cgroup_of=None, is_mine=None):
        self._proc = proc_root
        self._sysfs = sysfs_root
        self._cgroup_of = cgroup_of or (lambda pid: read_cgroup_path(pid, proc_root))
        self._is_mine = is_mine or (lambda pid: owned_by_current_user(pid, proc_root))

    def current_bytes(self, path: str) -> int | None:
        try:
            with open(os.path.join(self._sysfs, path.lstrip("/"), "memory.current"), encoding="ascii") as fh:
                return int(fh.read().strip())
        except (OSError, ValueError):
            return None

    def sample(self) -> dict[str, float]:
        """{cgroup: MB in use} for every cgroup holding one of the user's processes."""
        try:
            entries = os.listdir(self._proc)
        except OSError:
            return {}
        own = str(os.getpid())
        rss: dict[str, int] = {}
        for pid in entries:
            if not pid.isdigit() or pid == own or not self._is_mine(int(pid)):
                continue
            path = self._cgroup_of(int(pid))
            if path is None:
                continue
            rss[path] = rss.get(path, 0) + _rss_bytes(pid, self._proc)
        out: dict[str, float] = {}
        for path, rss_bytes in rss.items():
            current = self.current_bytes(path)
            out[path] = (current if current is not None else rss_bytes) / _MB
        return out
