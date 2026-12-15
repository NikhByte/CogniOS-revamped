"""FocusOS relief valve: throttle hog units while the machine is stressed, restore after.

Under memory pressure a memory hog is also capped at its current size (``MemoryHigh``),
so it cannot grow and push your apps into swap. The cap goes away with the restore.

Driven by ``pressure.PressureDetector``. Interactive apps (protect list) and the app
you are using (focused window, with the GNOME extension) are never touched. Every
action is recorded for later review.
"""
from __future__ import annotations

import os
import re

import config
from focusos import cgroup_actuator as act
from focusos.mem_usage import CgroupMemMeter

_PSI_AFTER_SEC = 30.0
_MB = 1024 * 1024
_CAP_HEADROOM = 1.05  # cap a little above current use: stop growth, do not force a shrink
WATCH_ONLY = "watch"  # FOCUS_MODE value: record what would happen, change nothing


def watch_only() -> bool:
    """True when FocusOS should only log what it would do (``FOCUS_MODE = "watch"``)."""
    return str(getattr(config, "FOCUS_MODE", "act")).strip().lower() == WATCH_ONLY


_SEP = r"[-._@\s]"


def name_matches(pattern: str, name: str) -> bool:
    """True when ``pattern`` appears in ``name`` as a whole word.

    Words are separated by ``-``, ``.``, ``_``, ``@`` or spaces, so ``obs`` matches
    ``obs`` and ``app-obs-12.scope`` but not ``jobs-runner``, and ``code`` does not
    match ``decoder``. Case is ignored.
    """
    pattern, name = pattern.strip().lower(), name.strip().lower()
    if not pattern or not name:
        return False
    return re.search(rf"(?:^|{_SEP}){re.escape(pattern)}(?:{_SEP}|$)", name) is not None


def _comms_in_cgroup(path: str, sysfs_root: str = "/sys/fs/cgroup", proc_root: str = "/proc") -> list[str]:
    names: list[str] = []
    try:
        with open(os.path.join(sysfs_root, path.lstrip("/"), "cgroup.procs"), encoding="utf-8") as fh:
            pids = [line.strip() for line in fh if line.strip()]
    except OSError:
        return names
    for pid in pids[:200]:
        try:
            with open(f"{proc_root}/{pid}/comm", encoding="utf-8") as fh:
                names.append(fh.read().strip())
        except OSError:
            continue
    return names


class ReliefController:
    def __init__(self, *, throttle=act.throttle, restore=act.restore, unit_for=act.unit_for_cgroup,
                 comms_for=_comms_in_cgroup, record=None, record_psi_after=None, focused_cgroup=None,
                 mem_bytes=None):
        self._throttle = throttle
        self._restore = restore
        self._unit_for = unit_for
        self._comms_for = comms_for
        # Callable returning the focused window's cgroup path (or None); see focused_app.FocusedApp.
        self._focused_cgroup = focused_cgroup or (lambda: None)
        # Callable returning a cgroup's memory use right now in bytes (or None).
        self._mem_bytes = mem_bytes or CgroupMemMeter().current_bytes
        self._record = record or (lambda **kw: None)
        self._record_psi_after = record_psi_after or (lambda action_id, psi: None)
        self.active: dict[str, dict] = {}  # unit -> {"cgroup", "low_since"}
        self._pending_psi: list[tuple[float, object]] = []  # (due_ts, action_id)
        self._last_eval = 0.0

    # --- helpers -------------------------------------------------------
    def is_protected(self, unit: str, cgroup_path: str) -> bool:
        patterns = [str(p) for p in getattr(config, "FOCUS_PROTECT_PATTERNS", []) if str(p).strip()]
        haystacks = [unit] + list(self._comms_for(cgroup_path))
        return any(name_matches(p, h) for p in patterns for h in haystacks)

    def _act(self, now, unit, action, before, after, psi, reason):
        return self._record(timestamp=now, unit=unit, action=action, weight_before=before,
                            weight_after=after, psi_at_action=psi, reason=reason)

    def _focused(self) -> str | None:
        if not getattr(config, "FOCUS_PROTECT_FOCUSED", True):
            return None
        try:
            return self._focused_cgroup()
        except Exception:
            return None

    def _memory_cap(self, culprit: dict) -> int | None:
        """Bytes to cap a memory hog at (its current size, never below the floor), or None."""
        if not getattr(config, "FOCUS_MEM_CAP", True):
            return None
        mem_mb = float(culprit.get("mem_mb") or 0.0)
        if mem_mb < float(getattr(config, "FOCUS_MIN_MEM_MB", 1024.0)):
            return None
        try:
            current = self._mem_bytes(culprit["cgroup"])
        except Exception:
            current = None
        size = max(float(current or 0), mem_mb * _MB) * _CAP_HEADROOM
        floor = float(getattr(config, "FOCUS_MEM_CAP_FLOOR_MB", 256.0)) * _MB
        return int(max(size, floor))

    def _throttle_new(self, now: float, psi: float, culprits: list[dict]) -> None:
        focused = self._focused()
        limit = int(getattr(config, "FOCUS_MAX_THROTTLED", 3))
        weight = int(getattr(config, "FOCUS_BG_WEIGHT", 20))
        for culprit in culprits:
            if len(self.active) >= limit:
                break
            path = culprit["cgroup"]
            unit = self._unit_for(path)
            if unit is None or unit in self.active or path == focused or self.is_protected(unit, path):
                continue
            dry = watch_only()
            cap = self._memory_cap(culprit)
            if dry or (self._throttle(unit, memory_high=cap) if cap else self._throttle(unit)):
                self.active[unit] = {"cgroup": path, "low_since": None, "dry": dry}
                usage = f"cpu {culprit.get('cpu_pct')}%"
                if culprit.get("io_mb_s"):
                    usage += f", disk {culprit.get('io_mb_s')} MB/s"
                if culprit.get("mem_mb"):
                    usage += f", memory {culprit.get('mem_mb'):.0f} MB"
                if cap:
                    usage += f", capped at {cap // _MB} MB"
                action_id = self._act(now, unit, "would throttle" if dry else "throttle", act.DEFAULT_WEIGHT,
                                      weight, psi, f"{usage} under stress")
                self._pending_psi.append((now + _PSI_AFTER_SEC, action_id))

    # --- public API ----------------------------------------------------
    def on_stress_start(self, now: float, psi: float, culprits: list[dict]) -> None:
        self._last_eval = now
        self._throttle_new(now, psi, culprits)

    def tick(self, now: float, psi: float, culprits: list[dict]) -> None:
        """Call every sample while STRESSED; re-evaluates every ``FOCUS_REEVAL_SEC``."""
        for due, action_id in list(self._pending_psi):
            if now >= due:
                self._record_psi_after(action_id, psi)
                self._pending_psi.remove((due, action_id))
        if now - self._last_eval < float(getattr(config, "FOCUS_REEVAL_SEC", 5.0)):
            return
        self._last_eval = now
        self._release_focused(now, psi)
        self._release_quiet(now, psi, culprits)
        self._throttle_new(now, psi, culprits)

    def _release_focused(self, now: float, psi: float) -> None:
        """You switched to a throttled app: give it full speed back right away."""
        focused = self._focused()
        if focused is None:
            return
        for unit, info in list(self.active.items()):
            if info["cgroup"] == focused:
                self._restore_unit(now, unit, psi, "you switched to it")

    def _release_quiet(self, now: float, psi: float, culprits: list[dict]) -> None:
        min_cpu = float(getattr(config, "FOCUS_MIN_CPU_PCT", 50.0)) / 2
        min_io = float(getattr(config, "FOCUS_MIN_IO_MBPS", 20.0)) / 2
        min_mem = float(getattr(config, "FOCUS_MIN_MEM_MB", 1024.0))
        busy = {
            c["cgroup"] for c in culprits
            if c.get("cpu_pct", 0.0) >= min_cpu or c.get("io_mb_s", 0.0) >= min_io
            or c.get("mem_mb", 0.0) >= min_mem
        }
        hold = float(getattr(config, "FOCUS_RELEASE_SEC", 30.0))
        for unit, info in list(self.active.items()):
            if info["cgroup"] in busy:
                info["low_since"] = None
                continue
            if info["low_since"] is None:
                info["low_since"] = now
            elif now - info["low_since"] >= hold:
                self._restore_unit(now, unit, psi, "unit went quiet")

    def _restore_unit(self, now: float, unit: str, psi: float, reason: str) -> None:
        weight = int(getattr(config, "FOCUS_BG_WEIGHT", 20))
        info = self.active.get(unit) or {}
        if info.get("dry"):
            self._act(now, unit, "would restore", weight, act.DEFAULT_WEIGHT, psi, reason)
        elif self._restore(unit):
            self._act(now, unit, "restore", weight, act.DEFAULT_WEIGHT, psi, reason)
        self.active.pop(unit, None)

    def restore_all(self, now: float, psi: float, reason: str) -> None:
        for unit in list(self.active):
            self._restore_unit(now, unit, psi, reason)
        self._pending_psi.clear()
