"""Can FocusOS actually work on this machine? A read-mostly readiness check.

    python -m focusos.selfcheck          # look only, change nothing
    python -m focusos.selfcheck --try    # also throttle and restore a short-lived test unit

Each line is OK, WARN (works, but with less effect) or FAIL (FocusOS cannot act).
The exit code is 1 if anything FAILed, else 0.
"""
from __future__ import annotations

import os
import subprocess
import sys
import time

import config
from focusos import cgroup_actuator as act

OK, WARN, FAIL = "OK", "WARN", "FAIL"
_CGROUP_ROOT = "/sys/fs/cgroup"
_TRY_CAP_BYTES = 256 * 1024 * 1024


def _run(*cmd: str, timeout: float = 5.0) -> subprocess.CompletedProcess | None:
    try:
        return subprocess.run(list(cmd), capture_output=True, text=True, timeout=timeout, check=False)
    except (OSError, subprocess.SubprocessError):
        return None


def _read(path: str) -> str | None:
    try:
        with open(path, encoding="utf-8") as fh:
            return fh.read()
    except OSError:
        return None


def check_cgroup_v2(root: str = _CGROUP_ROOT):
    if _read(os.path.join(root, "cgroup.controllers")) is None:
        return FAIL, "cgroup v2", "not found; FocusOS needs the unified cgroup hierarchy (default on Ubuntu 21.10+)"
    return OK, "cgroup v2", "unified hierarchy"


def check_psi(proc_root: str = "/proc"):
    missing = [k for k in ("cpu", "io", "memory") if _read(os.path.join(proc_root, "pressure", k)) is None]
    if missing:
        return FAIL, "pressure (PSI)", f"cannot read /proc/pressure/{', '.join(missing)}"
    return OK, "pressure (PSI)", "cpu, io and memory readable"


def check_rust_kernel():
    try:
        from focusos.kernel import is_rust_kernel_active
        active = is_rust_kernel_active()
    except Exception as exc:  # import error explains how to fix it
        return FAIL, "Rust kernel", str(exc).splitlines()[0]
    return (OK, "Rust kernel", "loaded") if active else (FAIL, "Rust kernel", "not loaded; run ./install.sh")


def check_user_manager(run=_run):
    res = run("systemctl", "--user", "show-environment")
    if res is None or res.returncode != 0:
        return FAIL, "systemd user manager", "not reachable; run this from your desktop session, not over sudo/su"
    return OK, "systemd user manager", "reachable"


def delegated_controllers(uid: int | None = None, root: str = _CGROUP_ROOT) -> set[str] | None:
    uid = os.getuid() if uid is None else uid
    text = _read(os.path.join(root, "user.slice", f"user-{uid}.slice", f"user@{uid}.service", "cgroup.controllers"))
    return None if text is None else set(text.split())


def check_delegation(controllers: set[str] | None):
    if controllers is None:
        return [(FAIL, "controllers for your apps", "user@.service cgroup not found")]
    out = [(OK, "CPU weight", "delegated") if "cpu" in controllers
           else (FAIL, "CPU weight", "cpu controller is not delegated to your user manager")]
    out.append((OK, "disk (IO) weight", "delegated") if "io" in controllers
               else (WARN, "disk (IO) weight", "io controller not delegated, so disk hogs cannot be slowed "
                     "(CPU relief still works). To enable: a drop-in with Delegate=cpu io memory pids for user@.service"))
    out.append((OK, "memory cap", "delegated") if "memory" in controllers
               else (WARN, "memory cap", "memory controller not delegated, so memory hogs cannot be capped"))
    return out


def check_service(run=_run):
    res = run("systemctl", "--user", "is-active", "cognios.service")
    state = res.stdout.strip() if res is not None else ""
    if state == "active":
        return OK, "cognios service", "running"
    return WARN, "cognios service", f"{state or 'not installed'}; install and start it with ./install.sh"


def check_leftovers(service_running: bool, units=None):
    units = act.throttled_units() if units is None else units
    if not units:
        return OK, "leftover throttles", "none"
    if service_running:
        return OK, "leftover throttles", f"{len(units)} unit(s) throttled right now by the running daemon"
    return WARN, "leftover throttles", (f"{', '.join(units)} still throttled with no daemon running; "
                                       "undo with: .venv/bin/python -m focusos.cgroup_actuator --restore-all")


def check_focus_extension(focused_app=None):
    if focused_app is None:
        from focusos.focused_app import FocusedApp
        focused_app = FocusedApp()
    hit = focused_app.focused()
    if focused_app.available:
        who = f"{hit[1]} (pid {hit[0]})" if hit else "no window focused"
        return OK, "focused-window extension", f"answering: {who}"
    return WARN, "focused-window extension", ("not answering (optional). Install with ./install.sh --gnome-extension, "
                                             "then log out and back in")


def check_mode():
    mode = str(getattr(config, "FOCUS_MODE", "act")).lower()
    if mode == "watch":
        return OK, "FocusOS mode", "watch only: it logs what it would do and changes nothing"
    return OK, "FocusOS mode", "act: it will slow down hogs under stress"


def try_throttle(run=_run, throttle=act.throttle, restore=act.restore, show=act._show, sleep=time.sleep,
                 memory: bool = True):
    """Start a throwaway ``sleep`` unit, throttle it (and cap its memory), restore it, stop it."""
    unit = f"cognios-selfcheck-{os.getpid()}.service"
    res = run("systemd-run", "--user", "--quiet", "--collect", f"--unit={unit}", "sleep", "60")
    if res is None or res.returncode != 0:
        detail = (res.stderr.strip().splitlines() or ["systemd-run failed"])[0] if res is not None else "no systemd-run"
        return [(FAIL, "live throttle test", f"could not start a test unit: {detail}")]
    out = []
    try:
        sleep(0.5)
        if not throttle(unit, memory_high=_TRY_CAP_BYTES if memory else None):
            return [(FAIL, "live throttle test", "systemd refused to lower CPU weight of a test unit")]
        out.append((OK, "live throttle test", "CPU and disk weight lowered on a test unit"))
        if memory:
            capped = show(unit, "MemoryHigh") == str(_TRY_CAP_BYTES)
            out.append((OK, "live memory cap test", "cap applied") if capped
                       else (WARN, "live memory cap test", "systemd did not apply MemoryHigh"))
        out.append((OK, "live restore test", "weights back to normal") if restore(unit)
                   else (FAIL, "live restore test", f"could not revert {unit}; run: systemctl --user revert {unit}"))
    finally:
        run("systemctl", "--user", "stop", unit)
    return out


def run_checks(do_try: bool = False) -> list[tuple[str, str, str]]:
    results = [check_cgroup_v2(), check_psi(), check_rust_kernel()]
    manager = check_user_manager()
    results.append(manager)
    controllers = delegated_controllers()
    results.extend(check_delegation(controllers))
    service = check_service()
    results.append(service)
    results.append(check_leftovers(service[2] == "running"))
    results.append(check_focus_extension())
    results.append(check_mode())
    if do_try:
        if manager[0] == OK and controllers is not None and "cpu" in controllers:
            results.extend(try_throttle(memory="memory" in controllers))
        else:
            results.append((FAIL, "live throttle test", "skipped: user manager or cpu controller missing"))
    return results


def main(argv=None) -> int:
    import argparse

    parser = argparse.ArgumentParser(description="Check whether FocusOS can work on this machine.")
    parser.add_argument("--try", dest="do_try", action="store_true",
                        help="also throttle and restore a short-lived test unit (changes nothing else)")
    args = parser.parse_args(argv)
    results = run_checks(do_try=args.do_try)
    width = max(len(label) for _s, label, _d in results)
    for status, label, detail in results:
        print(f"[{status:<4}] {label:<{width}}  {detail}")
    failed = sum(1 for s, _l, _d in results if s == FAIL)
    warned = sum(1 for s, _l, _d in results if s == WARN)
    print(f"\n{'Not ready' if failed else 'Ready'}: {failed} problem(s), {warned} warning(s).")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
