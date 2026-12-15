"""PSI-triggered stress detector for FocusOS.

CALM -> STRESSED when ``cpu_psi_some_avg10`` stays at or above ``FOCUS_PSI_ON``
for ``FOCUS_ON_SEC``; STRESSED -> CALM when it stays below ``FOCUS_PSI_OFF`` for
``FOCUS_OFF_SEC``. While stressed, the detector names the culprit cgroups: the
current user's processes grouped by their cgroup, with CPU% averaged over the
last ~10 s. This module only observes; it never changes any process.
"""
from __future__ import annotations

import os
from collections import deque
from dataclasses import dataclass, field

import config

CALM = "CALM"
STRESSED = "STRESSED"
_WINDOW_SEC = 10.0


def read_cgroup_path(pid: int, proc_root: str = "/proc") -> str | None:
    """The unified-hierarchy (``0::``) cgroup path of ``pid``, or None."""
    try:
        with open(f"{proc_root}/{int(pid)}/cgroup", encoding="utf-8") as fh:
            for line in fh:
                if line.startswith("0::"):
                    return line[3:].strip() or "/"
    except (OSError, ValueError):
        return None
    return None


def owned_by_current_user(pid: int, proc_root: str = "/proc") -> bool:
    try:
        return os.stat(f"{proc_root}/{int(pid)}").st_uid == os.getuid()
    except (OSError, ValueError):
        return False


@dataclass
class Episode:
    start_ts: float
    peak_psi: float
    culprits: list = field(default_factory=list)
    end_ts: float | None = None


class PressureDetector:
    def __init__(self, *, psi_on=None, psi_off=None, on_sec=None, off_sec=None, min_cpu_pct=None,
                 cgroup_of=read_cgroup_path, is_mine=owned_by_current_user):
        cfg = lambda name, default: float(getattr(config, name, default))  # noqa: E731
        self.psi_on = float(psi_on) if psi_on is not None else cfg("FOCUS_PSI_ON", 25.0)
        self.psi_off = float(psi_off) if psi_off is not None else cfg("FOCUS_PSI_OFF", 10.0)
        self.on_sec = float(on_sec) if on_sec is not None else cfg("FOCUS_ON_SEC", 10.0)
        self.off_sec = float(off_sec) if off_sec is not None else cfg("FOCUS_OFF_SEC", 30.0)
        self.min_cpu_pct = float(min_cpu_pct) if min_cpu_pct is not None else cfg("FOCUS_MIN_CPU_PCT", 50.0)
        self._cgroup_of = cgroup_of
        self._is_mine = is_mine
        self.state = CALM
        self.episode: Episode | None = None
        self._above_since: float | None = None
        self._below_since: float | None = None
        self._cg_history: deque = deque()  # (ts, {cgroup: cpu_pct})

    def _group(self, processes) -> dict[str, float]:
        totals: dict[str, float] = {}
        for proc in processes or ():
            pid = proc.get("pid")
            cpu = float(proc.get("cpu_percent") or 0.0)
            if pid is None or cpu <= 0.0 or not self._is_mine(pid):
                continue
            path = self._cgroup_of(pid)
            if path is None:
                continue
            totals[path] = totals.get(path, 0.0) + cpu
        return totals

    def _culprits(self, now: float) -> list[dict]:
        samples = [snap for ts, snap in self._cg_history if now - ts <= _WINDOW_SEC]
        if not samples:
            return []
        paths = {p for snap in samples for p in snap}
        out = []
        for path in paths:
            avg = sum(snap.get(path, 0.0) for snap in samples) / len(samples)
            if avg >= self.min_cpu_pct:
                out.append({"cgroup": path, "cpu_pct": round(avg, 1)})
        return sorted(out, key=lambda c: -c["cpu_pct"])

    def update(self, now: float, cpu_psi: float, processes=None):
        """Feed one sample. Returns ``("start", Episode)``, ``("end", Episode)`` or None."""
        psi = float(cpu_psi or 0.0)
        self._cg_history.append((now, self._group(processes)))
        while self._cg_history and now - self._cg_history[0][0] > _WINDOW_SEC:
            self._cg_history.popleft()

        if self.state == CALM:
            if psi >= self.psi_on:
                if self._above_since is None:
                    self._above_since = now
                if now - self._above_since >= self.on_sec:
                    self.state = STRESSED
                    self._above_since = None
                    self._below_since = None
                    self.episode = Episode(start_ts=now, peak_psi=psi, culprits=self._culprits(now))
                    return "start", self.episode
            else:
                self._above_since = None
            return None

        episode = self.episode
        episode.peak_psi = max(episode.peak_psi, psi)
        if not episode.culprits:
            episode.culprits = self._culprits(now)
        if psi < self.psi_off:
            if self._below_since is None:
                self._below_since = now
            if now - self._below_since >= self.off_sec:
                episode.end_ts = now
                self.state = CALM
                self._below_since = None
                self.episode = None
                return "end", episode
        else:
            self._below_since = None
        return None
