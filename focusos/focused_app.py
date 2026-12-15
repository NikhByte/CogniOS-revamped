"""Which app has keyboard focus right now (GNOME, via the CogniOS Focus extension).

The extension in ``extras/gnome-extension`` answers ``org.cognios.Focus.GetFocused``
on the session bus with the focused window's pid and window class. FocusOS uses it
to never throttle the cgroup of the app you are using. Without the extension (or
outside GNOME) every call returns None and FocusOS falls back to the protect list.
"""
from __future__ import annotations

import re
import shutil
import subprocess
import time

from focusos.pressure import read_cgroup_path

_CALL = [
    "gdbus", "call", "--session", "--timeout", "1",
    "--dest", "org.cognios.Focus",
    "--object-path", "/org/cognios/Focus",
    "--method", "org.cognios.Focus.GetFocused",
]
_REPLY = re.compile(r"^\(uint32 (\d+), '(.*)'\)$")


def parse_reply(text: str) -> tuple[int, str] | None:
    """``"(uint32 4242, 'firefox')"`` -> ``(4242, "firefox")``; None for no focus or junk."""
    m = _REPLY.match((text or "").strip())
    if not m:
        return None
    pid = int(m.group(1))
    return (pid, m.group(2)) if pid > 0 else None


class FocusedApp:
    """Cached lookup of the focused window's pid and cgroup."""

    def __init__(self, run=subprocess.run, cgroup_of=read_cgroup_path, clock=time.monotonic,
                 max_age_sec: float = 2.0, retry_after_sec: float = 60.0):
        self._run = run
        self._cgroup_of = cgroup_of
        self._clock = clock
        self._max_age = max_age_sec
        self._retry_after = retry_after_sec
        self._cached: tuple[int, str] | None = None
        self._cached_at: float | None = None
        self._unavailable_until = 0.0
        self.available: bool | None = None  # None = not asked yet

    def focused(self) -> tuple[int, str] | None:
        now = self._clock()
        if self._cached_at is not None and now - self._cached_at < self._max_age:
            return self._cached
        if now < self._unavailable_until:
            return None
        if shutil.which("gdbus") is None and self._run is subprocess.run:
            self.available = False
            self._unavailable_until = now + self._retry_after
            return None
        try:
            res = self._run(_CALL, capture_output=True, text=True, timeout=2)
        except (OSError, subprocess.SubprocessError):
            res = None
        if res is None or res.returncode != 0:
            # Extension missing or not GNOME: stop asking for a while.
            self.available = False
            self._unavailable_until = now + self._retry_after
            self._cached, self._cached_at = None, None
            return None
        self.available = True
        self._cached = parse_reply(res.stdout)
        self._cached_at = now
        return self._cached

    def cgroup(self) -> str | None:
        """Unified cgroup path of the focused window's process, or None."""
        hit = self.focused()
        return self._cgroup_of(hit[0]) if hit else None
