# CogniOS status

## What it does
- Collects system and per-process telemetry once a second (CPU, memory, disk, network, PSI, vmstat).
- OS Doctor flags trouble with PSI rules and a baseline learned on this machine, and explains the worst offender.
- BlackBox keeps the last 30 minutes and shows what happened before a freeze or crash.
- Desktop notifications (`notify-send`) for critical alerts.
- Optional AI (install with `./install.sh --ai`, then set `GROQ_API_KEY` or `GEMINI_API_KEY` in `.env`): plain-English OS Doctor explanations and BlackBox questions. Without it everything works offline with rule-based text.
- FocusOS watches CPU, disk and memory pressure (PSI). When the machine is stressed it lowers the systemd user-cgroup CPU and IO weight of busy background apps (busy = heavy CPU or heavy disk reads/writes), and restores them when pressure drops, the daemon stops or it restarts after a crash. Under memory pressure it also caps memory hogs (1 GB or more) at their current size with `MemoryHigh`, so they cannot keep growing; the cap is removed with the restore. Turn it off with `FOCUS_MEM_CAP = False`.

## Install
```bash
git clone https://github.com/NikhByte/CogniOS-revamped.git
cd CogniOS-revamped
./install.sh            # user service, no sudo
./install.sh --ai       # also install the optional AI packages
./install.sh --gnome-extension   # also protect the focused window (GNOME, log in again once)
./install.sh --check    # can FocusOS act here? (throttles and restores a test unit)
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
- Focused-window protection needs GNOME 45 or newer and the optional extension. A focused terminal protects the terminal app, not each tab, so builds rely on the build-tool entries in the protect list.
- The memory cap only works where the memory controller is delegated to the user manager (systemd default); if it is refused, FocusOS still lowers the weights. A capped app that keeps asking for memory gets slower (it is pushed to swap), not killed.
- Lowering IO weight only has an effect where the io controller is delegated to the user manager; CPU weight works on a default Ubuntu desktop.
- Not yet measured on the laptop: soak run, build speed-up under load (issue #36).

Open work: issues labelled `lean-core`.
