# CogniOS

CogniOS watches your Linux machine, spots when something is slowing it down, explains why, and eases pressure from background apps while you work. It runs in user space, with no kernel patches.

> Non-commercial student project by [DevlUp Labs](https://github.com/devlup-labs), IIT Jodhpur. See the notice at the end.

| | |
|---|---|
| ![System Overview tab](docs/media/system-overview.png) | ![OS Doctor tab](docs/media/os-doctor.png) |
| ![FocusOS tab](docs/media/focusos.png) | ![BlackBox tab](docs/media/blackbox.png) |

## What it does

- **Telemetry**: samples CPU, memory, disk, network, Pressure Stall Information from `/proc/pressure`, vmstat and the busiest processes every second into one SQLite database (WAL).
- **OS Doctor**: PSI rules plus a baseline learned on your machine flag unusual behaviour and name the worst offender. Optional AI explanations (Groq or Gemini) when installed with `--ai` and a key is set; a rule-based fallback otherwise.
- **BlackBox**: keeps the last 30 minutes of telemetry and shows what moved before a freeze, power loss or out-of-memory event. With AI installed you can also ask it questions in plain English.
- **Notifications**: desktop pop-ups (`notify-send`) for critical alerts.
- **FocusOS**: when CPU, disk or memory pressure stays high, lowers the CPU and IO weight of busy background apps through systemd user cgroups (and, under memory pressure, stops memory hogs from growing with a `MemoryHigh` cap), and restores them when pressure drops. Apps matching the protected list (including common build tools) are never touched. A "watch only" mode logs what it would do without changing anything. No `nice` changes and no root.

See `STATUS.md` for current state and open work.

## Layout

- `collectors/` telemetry samplers; `db.py` schema; `cognios_as_daemon.py` runs the worker threads.
- `os_doctor/` rules, baseline, alerts; `blackbox/` recorder and replay.
- `focusos/` `pressure.py` (PSI detector), `cgroup_actuator.py` (throttle and restore), `relief.py` (controller), `kernel.py` (Rust bridge).
- `rust/focusos_kernel/` PyO3 crate for hot paths; `dashboard/` Streamlit UI; `tests/`.

## Limits

- Linux only. It reads `/proc`, PSI, cgroups and systemd, so it won't run on macOS or Windows.
- Needs a systemd user session with cgroup v2. Programs launched from one terminal share a cgroup and cannot be told apart.
- With a Groq key set, process names and metrics are sent to Groq. Leave the key out to stay offline.
- Tested on Ubuntu with kernel 7.0 under Wayland only.

## Getting Started

> **Platform support:** CogniOS supports Linux only. Python 3.11+ and a Rust toolchain (`cargo` and `rustc`) are required. The launchers build and verify the Rust kernel before starting CogniOS.

```bash
git clone https://github.com/NikhByte/CogniOS-revamped.git
cd CogniOS-revamped
./install.sh                  # builds the venv and Rust kernel, installs a user systemd service
./install.sh --ai             # same, plus the optional AI packages
./start.sh                    # opens the dashboard at http://127.0.0.1:8501
./install.sh --uninstall      # add --purge to remove data
```

From source without the service:

```bash
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt 'maturin>=1.7,<2'
VIRTUAL_ENV="$PWD/.venv" .venv/bin/maturin develop --locked --release \
  --manifest-path rust/focusos_kernel/Cargo.toml
.venv/bin/python cognios_as_daemon.py     # daemon
./start.sh                                # dashboard
```

Optional: `./install.sh --gnome-extension` adds a tiny GNOME Shell extension (log out and back in once) that tells FocusOS which window has focus, so the app you are using is never slowed down, even if it is not on the protect list. It only answers on your local session bus.

Check that FocusOS can actually work on your machine: `./install.sh --check`. It checks cgroup v2, PSI, the Rust kernel, which controllers (CPU, disk, memory) systemd hands to your apps, the service, leftover throttles and the GNOME extension, then throttles and restores a throwaway test unit. Each line says OK, WARN (works with less effect) or FAIL, with how to fix it. `.venv/bin/python -m focusos.selfcheck` does the same without the live test.

Optional AI explanations: install with `./install.sh --ai` (or `pip install groq google-genai`), then put `GROQ_API_KEY=...` (or `GEMINI_API_KEY=...`) in `.env`.

## Running Tests

```bash
RUSTFLAGS="-D warnings" cargo test --manifest-path rust/focusos_kernel/Cargo.toml
VIRTUAL_ENV="$PWD/.venv" .venv/bin/maturin develop --locked --release \
  --manifest-path rust/focusos_kernel/Cargo.toml
.venv/bin/pytest -q
```

## License

This project is released under the **MIT License**.

---
>
> CogniOS is a **non-commercial student educational project** developed within [DevlUp Labs](https://github.com/devlup-labs), an open-source society at IIT Jodhpur, India. This repository is kept as a record of academic work.
>
> This project has **no affiliation with, and is not endorsed by or connected to, [cognios.ai](https://cognios.ai) or its owner**. The name is used here solely to identify this student project and not for any commercial product or service.
