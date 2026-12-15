"""PSI-triggered stress detector for FocusOS.

CALM -> STRESSED when ``cpu_psi_some_avg10`` stays at or above ``FOCUS_PSI_ON``
(or ``io_psi_some_avg10`` at or above ``FOCUS_IO_PSI_ON``) for ``FOCUS_ON_SEC``;
STRESSED -> CALM when both stay below their "off" thresholds for ``FOCUS_OFF_SEC``.
While stressed, the detector names the culprit cgroups: the current user's
processes grouped by their cgroup, with CPU% and disk MB/s averaged over the last
~10 s. This module only observes; it never changes any process.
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
    trigger: str = "cpu"  # "cpu", "io" or "cpu+io": which pressure started the episode


class PressureDetector:
    def __init__(self, *, psi_on=None, psi_off=None, on_sec=None, off_sec=None, min_cpu_pct=None,
                 io_psi_on=None, io_psi_off=None, min_io_mb_s=None,
                 cgroup_of=read_cgroup_path, is_mine=owned_by_current_user):
        cfg = lambda name, default: float(getattr(config, name, default))  # noqa: E731
        self.psi_on = float(psi_on) if psi_on is not None else cfg("FOCUS_PSI_ON", 25.0)
        self.psi_off = float(psi_off) if psi_off is not None else cfg("FOCUS_PSI_OFF", 10.0)
        self.on_sec = float(on_sec) if on_sec is not None else cfg("FOCUS_ON_SEC", 10.0)
        self.off_sec = float(off_sec) if off_sec is not None else cfg("FOCUS_OFF_SEC", 30.0)
        self.min_cpu_pct = float(min_cpu_pct) if min_cpu_pct is not None else cfg("FOCUS_MIN_CPU_PCT", 50.0)
        self.io_psi_on = float(io_psi_on) if io_psi_on is not None else cfg("FOCUS_IO_PSI_ON", 30.0)
        self.io_psi_off = float(io_psi_off) if io_psi_off is not None else cfg("FOCUS_IO_PSI_OFF", 10.0)
        self.min_io_mb_s = float(min_io_mb_s) if min_io_mb_s is not None else cfg("FOCUS_MIN_IO_MBPS", 20.0)
        self._cgroup_of = cgroup_of
        self._is_mine = is_mine
        self.state = CALM
        self.episode: Episode | None = None
        self._above_since: float | None = None
        self._below_since: float | None = None
        self._cg_history: deque = deque()  # (ts, {cgroup: cpu_pct})
        self._io_history: deque = deque()  # (ts, {cgroup: MB/s})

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

    @staticmethod
    def _averages(history: deque, now: float) -> dict[str, float]:
        samples = [snap for ts, snap in history if now - ts <= _WINDOW_SEC]
        if not samples:
            return {}
        paths = {p for snap in samples for p in snap}
        return {p: sum(snap.get(p, 0.0) for snap in samples) / len(samples) for p in paths}

    def culprits(self, now: float) -> list[dict]:
        """Cgroups using at least ``min_cpu_pct`` CPU or ``min_io_mb_s`` disk I/O, heaviest first."""
        cpu = self._averages(self._cg_history, now)
        io = self._averages(self._io_history, now)
        out = []
        for path in set(cpu) | set(io):
            c, d = cpu.get(path, 0.0), io.get(path, 0.0)
            if c >= self.min_cpu_pct or d >= self.min_io_mb_s:
                out.append({"cgroup": path, "cpu_pct": round(c, 1), "io_mb_s": round(d, 1)})
        return sorted(out, key=lambda x: -max(x["cpu_pct"] / self.min_cpu_pct, x["io_mb_s"] / self.min_io_mb_s))

    def io_watch_needed(self, io_psi) -> bool:
        """Whether per-cgroup I/O should be sampled now (disk pressure building, or already stressed)."""
        return self.state == STRESSED or float(io_psi or 0.0) >= self.io_psi_off

    def update(self, now: float, cpu_psi: float, processes=None, io_psi=None, io_by_cgroup=None):
        """Feed one sample. Returns ``("start", Episode)``, ``("end", Episode)`` or None.

        ``io_by_cgroup`` is {cgroup: MB/s} from ``io_usage.CgroupIoMeter`` (optional).
        """
        cpu = float(cpu_psi or 0.0)
        io = float(io_psi or 0.0)
        psi = max(cpu, io)
        self._cg_history.append((now, self._group(processes)))
        self._io_history.append((now, dict(io_by_cgroup or {})))
        for hist in (self._cg_history, self._io_history):
            while hist and now - hist[0][0] > _WINDOW_SEC:
                hist.popleft()

        if self.state == CALM:
            if cpu >= self.psi_on or io >= self.io_psi_on:
                if self._above_since is None:
                    self._above_since = now
                if now - self._above_since >= self.on_sec:
                    self.state = STRESSED
                    self._above_since = None
                    self._below_since = None
                    trigger = "+".join(n for n, hit in (("cpu", cpu >= self.psi_on), ("io", io >= self.io_psi_on)) if hit)
                    self.episode = Episode(start_ts=now, peak_psi=psi, culprits=self.culprits(now), trigger=trigger)
                    return "start", self.episode
            else:
                self._above_since = None
            return None

        episode = self.episode
        episode.peak_psi = max(episode.peak_psi, psi)
        if not episode.culprits:
            episode.culprits = self.culprits(now)
        if cpu < self.psi_off and io < self.io_psi_off:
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
