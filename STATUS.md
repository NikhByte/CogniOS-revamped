# CogniOS status

## What it does
- Collects system and per-process telemetry once a second (CPU, memory, disk, network, PSI, vmstat).
- OS Doctor flags trouble with PSI rules and a baseline learned on this machine, and explains the worst offender.
- BlackBox keeps the last 30 minutes and shows what happened before a freeze or crash.
- FocusOS watches CPU pressure (PSI). When the machine is stressed it lowers the systemd user-cgroup CPU and IO weight of busy background apps, and restores them when pressure drops, the daemon stops or it restarts after a crash.

## Install
```bash
git clone https://github.com/NikhByte/CogniOS-revamped.git
cd CogniOS-revamped
./install.sh            # user service, no sudo
./install.sh --uninstall [--purge]
```
Dashboard: `./start.sh` (http://127.0.0.1:8501).

## Verify
```bash
systemctl --user status cognios
.venv/bin/python -m pytest -q
RUSTFLAGS="-D warnings" cargo test --manifest-path rust/focusos_kernel/Cargo.toml
```

## Limitations
- Linux only (needs /proc, PSI, cgroup v2, systemd user session).
- Hogs started from the same terminal share one cgroup, so they cannot be separated.
- Not yet measured on the laptop: soak run, build speed-up under load (issue #36).

Open work: issues labelled `lean-core`.
