"""FocusOS relief valve: throttle CPU-hog units while the machine is stressed, restore after.

Driven by ``pressure.PressureDetector``. Interactive apps (protect list) and the app
you are using (focused window, with the GNOME extension) are never touched. Every
action is recorded for later review.
"""
from __future__ import annotations

import os
import re

import config
from focusos import cgroup_actuator as act

_PSI_AFTER_SEC = 30.0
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
                 comms_for=_comms_in_cgroup, record=None, record_psi_after=None, focused_cgroup=None):
        self._throttle = throttle
        self._restore = restore
        self._unit_for = unit_for
        self._comms_for = comms_for
        # Callable returning the focused window's cgroup path (or None); see focused_app.FocusedApp.
        self._focused_cgroup = focused_cgroup or (lambda: None)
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
            if dry or self._throttle(unit):
                self.active[unit] = {"cgroup": path, "low_since": None, "dry": dry}
                usage = f"cpu {culprit.get('cpu_pct')}%"
                if culprit.get("io_mb_s"):
                    usage += f", disk {culprit.get('io_mb_s')} MB/s"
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
        busy = {
            c["cgroup"] for c in culprits
            if c.get("cpu_pct", 0.0) >= min_cpu or c.get("io_mb_s", 0.0) >= min_io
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
