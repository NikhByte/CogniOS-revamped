"""Unprivileged CPU/IO/memory relief through the user's own systemd manager.

Every desktop app runs in its own scope under ``user@<uid>.service``. The user
manager may change ``CPUWeight``/``IOWeight``/``MemoryHigh`` of those units without root, and
``systemctl --user revert`` removes the change completely. Nothing outside the
user manager is ever touched.
"""
from __future__ import annotations

import json
import os
import re
import subprocess
import tempfile

import config

_USER_MANAGER = re.compile(r"(?:^|/)user@(\d+)\.service/(.+)$")
DEFAULT_WEIGHT = 100
_CMD_TIMEOUT_SEC = 5


def state_path() -> str:
    override = getattr(config, "FOCUS_THROTTLE_STATE_PATH", "")
    if override:
        return override
    base = os.environ.get("XDG_STATE_HOME") or os.path.join(os.path.expanduser("~"), ".local", "state")
    return os.path.join(base, "cognios", "throttled.json")


def unit_for_cgroup(path: str | None, uid: int | None = None) -> str | None:
    """The systemd unit of a cgroup path, only for ``.scope``/``.service`` units of this user's manager."""
    if not path:
        return None
    match = _USER_MANAGER.search(path)
    if not match:
        return None
    if int(match.group(1)) != (os.getuid() if uid is None else uid):
        return None
    leaf = match.group(2).rstrip("/").split("/")[-1]
    if not (leaf.endswith(".scope") or leaf.endswith(".service")):
        return None
    if leaf.startswith("session-") or leaf.startswith("user@") or leaf.startswith("dbus"):
        return None
    return leaf


def _systemctl(*args: str) -> subprocess.CompletedProcess:
    return subprocess.run(
        ["systemctl", "--user", *args], capture_output=True, text=True, timeout=_CMD_TIMEOUT_SEC, check=False
    )


def _show(unit: str, prop: str) -> str | None:
    try:
        res = _systemctl("show", "-p", prop, "--value", unit)
    except (OSError, subprocess.SubprocessError):
        return None
    return res.stdout.strip() if res.returncode == 0 else None


def _sysfs_weight(control_group: str | None) -> str | None:
    if not control_group:
        return None
    try:
        with open(os.path.join("/sys/fs/cgroup", control_group.lstrip("/"), "cpu.weight"), encoding="utf-8") as fh:
            return fh.read().strip()
    except OSError:
        return None


def _load_state(path: str | None = None) -> dict:
    try:
        with open(path or state_path(), encoding="utf-8") as fh:
            data = json.load(fh)
        return data if isinstance(data, dict) else {}
    except (OSError, ValueError):
        return {}


def _save_state(state: dict, path: str | None = None) -> None:
    target = path or state_path()
    os.makedirs(os.path.dirname(target), exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=os.path.dirname(target), prefix=".throttled-")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            json.dump(state, fh)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp, target)
    except BaseException:
        try:
            os.unlink(tmp)
        except OSError:
            pass
        raise


def _own_unit() -> str | None:
    try:
        with open("/proc/self/cgroup", encoding="utf-8") as fh:
            for line in fh:
                if line.startswith("0::"):
                    return unit_for_cgroup(line[3:].strip())
    except OSError:
        pass
    return None


def _cap_memory(unit: str, memory_high: int) -> bool:
    """Best effort: set ``MemoryHigh`` so the unit cannot grow further. True if systemd reports it."""
    try:
        res = _systemctl("set-property", "--runtime", unit, f"MemoryHigh={int(memory_high)}")
    except (OSError, subprocess.SubprocessError):
        return False
    return res.returncode == 0 and _show(unit, "MemoryHigh") == str(int(memory_high))


def throttle(unit: str, cpu_weight: int | None = None, io_weight: int | None = None, protected=(),
             memory_high: int | None = None) -> bool:
    """Lower CPU/IO weight of ``unit``. True only if systemd and sysfs both report the new weight.

    With ``memory_high`` (bytes) the unit is also capped at that size, best effort: where the
    memory controller is not delegated to the user manager the cap is skipped, the weights stay.
    """
    cpu_weight = int(cpu_weight if cpu_weight is not None else getattr(config, "FOCUS_BG_WEIGHT", 20))
    io_weight = int(io_weight if io_weight is not None else getattr(config, "FOCUS_BG_IO_WEIGHT", 20))
    if unit_for_cgroup(f"user@{os.getuid()}.service/app.slice/{unit}") is None:
        return False
    if unit in protected or unit == _own_unit():
        return False

    # Record the unit BEFORE acting so a crash can always be undone.
    state = _load_state()
    state[unit] = {"cpu_weight": cpu_weight, "io_weight": io_weight}
    if memory_high:
        state[unit]["memory_high"] = int(memory_high)
    _save_state(state)

    ok = False
    try:
        res = _systemctl("set-property", "--runtime", unit, f"CPUWeight={cpu_weight}", f"IOWeight={io_weight}")
        if res.returncode == 0:
            shown = _show(unit, "CPUWeight")
            sysfs = _sysfs_weight(_show(unit, "ControlGroup"))
            ok = shown == str(cpu_weight) and sysfs == str(cpu_weight)
    except (OSError, subprocess.SubprocessError):
        ok = False
    if not ok:
        restore(unit)  # undo any partial change and forget the unit
    elif memory_high:
        _cap_memory(unit, memory_high)
    return ok


def restore(unit: str) -> bool:
    """Revert ``unit`` and drop it from the state file. True if its weight is back to default."""
    try:
        res = _systemctl("revert", unit)
        reverted = res.returncode == 0
    except (OSError, subprocess.SubprocessError):
        reverted = False
    weight = _show(unit, "CPUWeight") if reverted else None
    done = reverted and weight in (str(DEFAULT_WEIGHT), "[not set]", "")
    if done and "memory_high" in (_load_state().get(unit) or {}):
        done = _show(unit, "MemoryHigh") in ("infinity", "[not set]", "")
    if done or not _unit_exists(unit):
        state = _load_state()
        if state.pop(unit, None) is not None:
            _save_state(state)
    return done


def _unit_exists(unit: str) -> bool:
    return _show(unit, "LoadState") not in (None, "not-found")


def throttled_units() -> list[str]:
    return sorted(_load_state())


def restore_all_on_startup() -> list[str]:
    """Revert every unit left in the state file by a previous run. Returns the units reverted."""
    reverted = []
    for unit in list(_load_state()):
        if restore(unit):
            reverted.append(unit)
    return reverted


def main(argv=None) -> int:
    import argparse

    parser = argparse.ArgumentParser(description="Undo CogniOS CPU-weight throttling.")
    parser.add_argument("--restore-all", action="store_true", help="revert every unit CogniOS throttled")
    args = parser.parse_args(argv)
    if args.restore_all:
        reverted = restore_all_on_startup()
        print(f"restored {len(reverted)} unit(s)")
        return 0
    parser.print_help()
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
