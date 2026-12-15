# FocusOS

PSI-triggered relief valve. When CPU pressure stays high, the busiest background cgroups get a low CPU and IO weight via systemd; they are restored when pressure drops.

- `pressure.py`: `PressureDetector` (CALM/STRESSED with hysteresis, culprit cgroups).
- `cgroup_actuator.py`: throttle and restore with a crash-safe state file; `python -m focusos.cgroup_actuator --restore-all`.
- `relief.py`: `ReliefController` picks culprits, honours the protected-app list and the max-throttled limit.
- `kernel.py`: bridge to the Rust crate `rust/focusos_kernel`.

Thresholds live in `config.py` (`FOCUS_*`).
