# CogniOS Stabilization & Simplification Plan (`RECOVERY_PLAN.md`)

> **Purpose:** Single source of truth for stabilizing, simplifying, and restoring `NikhByte/CogniOS-revamped` cleanly across **Codex** and **Antigravity** sessions. Work strictly top-to-bottom in small verified increments so pausing or switching tools at any moment never loses context or breaks `main`.

---

## 1. Active Checkpoint (Read & Update Every Run)
* **Current Branch / Baseline:** `main` @ `7702792` + `R3.3` complete (`R3.3` in `Phase R3`)
* **Next Checklist Item (`[ ]`):** **`R3.4`** — Reduce `dashboard/data_provider.py` (`2,154` LOC) & add shared read-only SQLite connection helper
* **In-Progress Notes / Partial Work:** ``
* **Last Verified By:** `Antigravity` on `2026-12-09 18:10 IST` (`.venv/bin/pytest -q` `126 passed in 19.72s`, `.venv/bin/python -W error::ResourceWarning -m unittest discover -s tests -q` `Ran 126 tests in 17.948s`, `0` warnings)
* **Rule for Switching Between Codex & Antigravity:** Never rely on chat memory across tools. Before stopping or switching, update this block, mark completed checkboxes `[x]` (or `[~]` if paused mid-step with notes), append a row to **Section 6**, update `HANDOFF.md` once PR #15 is merged, commit, and push `main`.

---

## 2. Recursive Execution Protocol (Run on Every Step)
1. **Orient (`< 30s`):** Read [AGENTS.md](AGENTS.md), [RECOVERY_PLAN.md](RECOVERY_PLAN.md), and [HANDOFF.md](HANDOFF.md). Run `git status --short`, `git branch --show-current`, and `gh pr list -R NikhByte/CogniOS-revamped --state open`. Ensure `.venv`'s `focusos_kernel` matches the checked-out branch (`maturin develop --release`).
2. **Select ONE Item:** Pick the single `[~]` item in **Section 1**, or the highest-priority unchecked `[ ]` item from **Section 4** (`R0` -> `R1` -> `R2` -> `R3` -> `R4`). Do not mix multiple phases in one commit.
3. **Fix & Subtract Complexity:** Prefer deleting broken magic/shortcuts and fixing root causes over adding new frameworks or abstractions. Never build anything parked in **Section 5 (Deferred / Ambitious Park)** unless explicitly requested.
4. **Recurse on Discovery:** If fixing one item uncovers a new defect or regression, immediately add a focused `[ ]` sub-item (`R#.#a`) under the active phase so nothing gets swept under the rug.
5. **Verify Locally Before Marking `[x]`:**
   * Rust changed -> `PATH="$HOME/.cargo/bin:$PATH" RUSTFLAGS="-D warnings" cargo test --manifest-path rust/focusos_kernel/Cargo.toml` and `PATH="$HOME/.cargo/bin:$PATH" VIRTUAL_ENV="$PWD/.venv" .venv/bin/maturin develop --release --manifest-path rust/focusos_kernel/Cargo.toml`
   * Full suite -> `.venv/bin/pytest -q` (using `PYTHONPATH=.` until `R0.3` lands) and `PYTHONPATH=. .venv/bin/python -W default::ResourceWarning -m unittest discover -s tests -q`
   * Daemon / UI changed -> verify live daemon + `http://127.0.0.1:8501` renders cleanly with zero tracebacks or log errors
6. **Checkpoint & Push:** Mark `[x]`, update **Section 1**, append **Section 6**, update `HANDOFF.md`, commit cleanly, and push.

---

## 3. Priority Order of Hurdles (Most Important First)
1. **`R0` — Unblock Repo, CI, and Dev Ergonomics First:** If PR #15 remains unmerged on a branch, CI skips Rust + 11/16 test files, bare `pytest` fails with 15 `ModuleNotFoundError`s, and automated Jules tasks keep firing merge-conflicted PRs, every future edit pays a manual rework tax.
2. **`R1` — Stop Host-Safety & Core Telemetry Bugs:** Unprivileged `BROWSING` (`bg_nice=2`) currently depresses user processes it cannot restore (`AccessDenied` on `+2 -> 0`); `FocusOS conf: 0.0` starves `RollingIQRCalibrator` so `os_doctor.db` is never populated; noisy XGBoost `GAMING`/`VIDEO_CALL` predictions override zero-evidence desktop activity.
3. **`R2` — Fix UI & Telemetry Lies in the Dashboard:** `blackbox_view.py` caches `ai_postmortem` permanently (`8` vs `6` contradiction on screen); `MEM_STD_FLOOR = 0.2` produces `46.5σ` startup cliffs; `Extended Process Table (Top 20)` silently truncates to 5–10 rows; static HTML/bars (`width:70%/30%`, hardcoded labels, fake `21/100` warmup gauge) mask real state.
4. **`R3` — Simplify Bloat, Test Slowdowns & File Sprawl:** Cut `PySide6` wrapper / duplicate `5.57 MB` `.joblib` pickles (once decoupled safely with `test_code_health.py`), speed up `10.06s` sleeping unit tests (`test_unified_process_publisher.py`), trim `<sys>:0` `ResourceWarning`s, reduce `data_provider.py` (`2,154` LOC) query/connection churn, and soften OS Doctor's 2-minute cold-start blind spot.
5. **`R4` — End-to-End Live Verification:** Verify sustained live daemon + browser operation (`cognios_as_daemon.py` + `http://127.0.0.1:8501`) with clean shutdown rollback (`0` stuck processes in `process_state_registry`, live `os_doctor.db` healthy ticks, consistent BlackBox counts, 100% green CI).

---

## 4. Detailed Plain Stabilization Checklist

### Phase R0 — Converge `main`, Make CI Honest & Fix Dev Setup (`Do First`)
- [x] **`R0.1` Merge green PR #15 cleanly into `main`**
  * Verified CI (`2 successful`), merged PR #15 (`445c73c`), deleted remote/local Stitch branch, rebuilt `.venv` (`maturin develop --release`, `0` warnings), verified `14` Rust tests + `115` pytest + `115` unittest on `main`.
- [x] **`R0.2` Pause new Jules feature tasks until `R0`–`R2` finish & clean stale insights**
  * Inspected `jules insights list -w fd003580-c895-41e9-82af-e5f111ff8959` (`90d5820e`, `ad170135`, `e2b3a434`, `9a116314`, `ff0c7d25`, `7e9978c0`), folded real runtime stability items recursively into `R1.5`–`R1.7`, and paused launching net-new Jules feature tasks until stabilization finishes.
- [x] **`R0.3` Fix `pyproject.toml` so bare `.venv/bin/pytest` works without `PYTHONPATH=.`**
  * Added `[tool.pytest.ini_options]` (`pythonpath = ["."]`, `testpaths = ["tests"]`); verified bare `.venv/bin/pytest -q` (`115 passed` cleanly).
- [x] **`R0.4` Make GitHub Actions CI run Rust tests + all 16 Python test files**
  * Updated `.github/workflows/code-health.yml` to execute `RUSTFLAGS="-D warnings" cargo test` and full `.venv/bin/pytest -v` (plus `--profile-overhead` and pruned-package check).
- [x] **`R0.5` Fix `start.sh` so fresh/branch-switched local runs build `focusos_kernel`**
  * Updated `start.sh` to detect missing/stale `focusos_kernel` `.so` vs `rust/focusos_kernel/{src,Cargo.toml,Cargo.lock}` and auto-build via `maturin develop --release` when `cargo`+`maturin` exist (warning cleanly on pure-Python fallback); verified `bash -n start.sh` and `./start.sh --profile-overhead`.

### Phase R1 — Host Safety, Scheduling Guards & ML/Calibration Correctness
- [x] **`R1.1` Prevent unprivileged one-way `nice` depression in FocusOS**
  * Updated `allow_bg_depress` in `rust/focusos_kernel/src/actuation.rs` (`has_cap_sys_nice || (target_nice < 0 && !target_candidates.is_empty())`) and matching Python fallback in `focusos/optimisation.py` so unprivileged `BROWSING` (`target_nice=0, bg_nice=2`) never depresses non-restorable host user processes, while mocked elevated-foreground tests keep parity; added unprivileged `BROWSING` parity tests in `tests/test_rust_actuation_rollback.py` (`test_01` & `test_02`). Verified: `cargo test` `14 passed`, `maturin develop --release` `0` warnings, `.venv/bin/pytest -q` `115 passed`, `unittest` `Ran 115 tests` `OK`.
- [x] **`R1.2` Stop `FocusOS conf: 0.0` starvation & ensure OS Doctor host models persist/reload cleanly** *(recursively expanded with `ad170135`)*
  * Added thread-safe `sync_doctor_workload_from_state()` in `cognios_as_daemon.py` (`_doctor_workload_lock`, passing `max(score, ml_confidence)` on `CONFIRMED`/`OPTIMIZED` and `>= 0.70` on `IDLE` while zeroing confidence on `OBSERVING`/`RESTORING`), fixed `os_doctor/i_forest_predict.py` (`load_available_models(workloads_cfg=workloads_cfg)`) so restarts load validated `HOST_WORKLOADS`, updated `os_doctor/rule_diagnosis.py` (`load_all_baselines()`) and `os_doctor/llm_layer.py` (`_get_rule_baselines()`) to prefer/hot-reload verified host scalers, and added `test_07_daemon_sync_populates_calibrator_and_reloads_host_models` in `tests/test_rust_calibrator_and_persistence.py`. Verified: `.venv/bin/pytest -q` `116 passed`.
- [x] **`R1.3` Reconcile `config.OS_DOCTOR_DB_PATH` location and add missing `os_doctor` check**
  * Standardized canonical root `./os_doctor.db` (`config.OS_DOCTOR_DB_PATH`, distinguished from `os_doctor/alerts.db`) across `config.py`, `os_doctor/os_doctor_db.py` (`resolve_os_doctor_db_path()`), and `dashboard/data_provider.py` (`_resolve_os_doctor_db_path()`, `get_os_doctor_calibration_status()`, plus `get_daemon_status()` & `get_os_doctor_summary_stats()` health telemetry); added `test_08` in `tests/test_rust_calibrator_and_persistence.py`. Verified: `.venv/bin/pytest -q` `117 passed`.
- [x] **`R1.4` Gate noisy XGBoost `GAMING`/`VIDEO_CALL` overrides & fix missing-PSI/network feature shortcuts** *(recursively expanded with `7e9978c0`)*
  * Added `_is_ml_promotion_grounded()` in `focusos/state_manager.py` blocking ungrounded XGBoost `GAMING` (0 gaming processes / `< 30%` CPU / conflicting active workload) and `VIDEO_CALL` (no native call process, active compiler/coding load, or idle browser tab `< 15%` CPU attr & `< 0.15 MB/s` / `< 0.60` UDP ratio) at both the `IDLE` gate and ML override branches while preserving genuine browser WebRTC promotion; kept `network_symmetry > 0.02` & missing-PSI `0.0` defaults aligned with `test_time_parser_and_session_guards.py` and `preprocessor.json` (`A3` retrain prerequisite); added `test_10` in `tests/test_rule_engine.py`. Verified: `.venv/bin/pytest -q` `118 passed`.
- [x] **`R1.5` Clean daemon shutdown & thread-safe state sharing (`e2b3a434`)** *(discovered via `R0.2` audit)*
  * Passed `stop_event` to `run_llm_daemon(stop_event=...)` in `os_doctor/llm_layer.py` + `cognios_as_daemon.py` (`t5`/`t6` joined on exit; `run_layer1_loop` & `run_llm_daemon` close SQLite handles on error paths), updated `blackbox/heartbeat.py:detect_crash_via_systemd()` to return `False` on missing/empty/timed-out `journalctl` output, added per-connection locked `_last_prune_times` (preserving `_last_prune_time` test compatibility) in `blackbox/recorder.py`, and added `test_11` in `tests/test_time_parser_and_session_guards.py`. Verified: `.venv/bin/pytest -q` `119 passed`.
- [x] **`R1.6` Make saved dashboard config overrides apply cleanly at runtime (`9a116314`)** *(discovered via `R0.2` audit)*
  * Unified `config.py` override application (`_apply_override_mapping()` shared between `load_config_overrides()` and `save_config_overrides()`, syncing `os.environ` `GROQ_MODEL`/`GROQ_API_KEY` and invalidating caches), updated `notifier.py` (`_get_notifier_thresholds()`) to reload live `BLACKBOX_*_CRITICAL` limits each tick, stopped `blackbox/nl_query.py` (`model: str | None = None`) & `os_doctor/llm_layer.py` from freezing import-time Groq settings, and added `dp.render_live_fragment()` across all 4 `dashboard/views/*.py` + `dashboard/app.py` honoring `AUTO_REFRESH`; added `test_09` in `tests/test_os_doctor_llm_layer.py`. Verified: `.venv/bin/pytest -q` `120 passed`.
- [x] **`R1.7` Fix NL query false off-topic blocks & LLM alert payload guards (`ff0c7d25`)** *(discovered via `R0.2` audit)*
  * Fixed `blackbox/nl_query.py` (`_compile_on_topic_regex` supporting spaces/hyphens/dots, expanded domain keywords incl. `ram`, `pid/pids`, `workload`, `alerts`, unified `_GENERAL_QUESTION_RE` against `_ON_TOPIC_REGEX`, locked `_chat_history` storing concise Q/A turns instead of repeating raw telemetry dumps), hardened `os_doctor/llm_layer.py` (thread-safe LRU/expiry-pruned `_recent_calls`, `dict`/finite-`float` type validation across `parse_llm_response`, `get_top_system_metrics`, `compute_severity_and_confidence`, and `process_alert`), and added `test_10` in `tests/test_os_doctor_llm_layer.py`. Verified: `.venv/bin/pytest -q` `121 passed`.

### Phase R2 — Make Dashboard UI & BlackBox Telemetry Honest
- [x] **`R2.1` Fix stale `ai_postmortem` caching in BlackBox (`8` vs `6` incidents mismatch)**
  * Added `sync_ai_postmortem_state()` in `dashboard/views/blackbox_view.py` syncing `st.session_state["ai_postmortem"]` against `(scrub_val, row_count, span_str, incident_count, last_beat, len(event_chain))` while preserving same-window custom Q&A until scrub changes, added `reload_config_overrides_if_changed()` inside `dashboard/data_provider.py:get_ai_post_mortem()`, and added `test_10` in `tests/test_blackbox_numpy_ttl_unification.py`. Verified: `.venv/bin/pytest -q` `122 passed`.
- [x] **`R2.2` Fix cold-start `46.5σ` Z-score distortion in BlackBox replay**
  * Added warmup smoothing (`n < 120`: full-window dispersion + warmup std floors `5.0`/`2.5`/`2.0`/`2.0` while preserving exact steady-state floors for `n >= 120`) symmetrically across `blackbox/replay.py` and `rust/focusos_kernel/src/lib.rs` (`bb_compute_baseline`), added Cargo test `test_blackbox_warmup_baseline_smoothing`, and added Rust-vs-Python parity test `test_04_cold_start_warmup_zscore_smoothing_parity` in `tests/test_blackbox_parity.py`. Verified: `cargo test` `15 passed`, `maturin develop --release` `0` warnings, `.venv/bin/pytest -q` `123 passed`.
- [x] **`R2.3` Make `System Overview` Process Table match its label (`Top 20` vs `Top 10`)**
  * Added `dp.get_extended_processes_list(20)` (TTL-cached live `sample_top_processes(top_n=20)` with `_read_fresh_sqlite_processes()` fallback) and `system_overview.format_extended_process_label()` so the expander header count and table row count always agree (showing real 20 live rows instead of truncating to 6); added `test_08` in `tests/test_unified_process_publisher.py`. Verified: `.venv/bin/pytest -q` `124 passed`.
- [x] **`R2.4` Replace static/synthetic UI placeholders with genuine live status states**
  * Bound sidebar daemon status pill cleanly to `daemon_status["is_running"]` (`DAEMON ONLINE` vs `DAEMON IDLE` via `render_sidebar_daemon_badge()` in `dashboard/app.py`), replaced synthetic `int(cpu*0.55 + mem*0.45)` + hardcoded `"MODEL: i-Forest (L4)"` with genuine `WARMING UP` / `NOMINAL` / `Host-Adapted X/4` / alert index in `dashboard/data_provider.py` + `dashboard/views/os_doctor_view.py`, wired real proportional `User / Sys` bar via `compute_cpu_time_split()`, and added `test_13` in `tests/test_os_doctor_baselines.py`. Verified: `.venv/bin/pytest -q` `125 passed`.

### Phase R3 — Simplify Architecture, Remove Dead Baggage & Speed Up Loops
- [x] **`R3.1` Prune legacy `5.57 MB` `.joblib` pickles or decouple runtime tests/config from `.joblib`**
  * Deleted 4 shipped `iso_forest_*.joblib` binaries (`os_doctor/models/` `7.3M -> 2.0M`), switched `config.py`, `os_doctor/i_forest_train.py`, `os_doctor/i_forest_predict.py` (`JsonIsolationForest.from_json_file()` only), `os_doctor/models/manifest.json`, `requirements.txt`, `pyproject.toml`, `uv.lock`, docs, and tests strictly to `iso_forest_*.json`. Verified: `.venv/bin/pytest -q` `125 passed` (`26.73s`), `unittest` `Ran 125 tests` (`24.811s`), `main.py --profile-overhead` `0.84 ms`, `uv lock --check` `0`.
- [x] **`R3.2` Decide & simplify dual UI baggage (`PySide6` wrapper vs browser-only)**
  * Moved `PySide6>=6.7.0` out of core `pyproject.toml` dependencies (`uv.lock` & `requirements.txt`) into `[project.optional-dependencies] desktop`, switched `main.py` `--ui` default to `"browser"`, updated `install.sh` desktop entry + `README.md` / `dashboard/app.py`, guarded `dashboard/desktop.py` (`is_desktop_ui_available()` / `RuntimeError` fallback) and `main.py` cleanly, and added `test_07` in `tests/test_code_health.py`. Verified: `.venv/bin/pytest -q` `126 passed` (`26.55s`), `uv lock --check` `0`.
- [x] **`R3.3` Eliminate wall-clock sleeps in `tests/test_unified_process_publisher.py` & shutdown `ResourceWarning`s**
  * Closed leaked SQLite handle on missing-table errors inside `focusos/process_state.py:_db_clear` (`try/finally: conn.close()`), added optional `poll_interval: float = 1.0` to `cognios_as_daemon.py:run_layer1_loop`, and replaced blind `5.35s`/`4.35s` sleeps in `tests/test_unified_process_publisher.py` (`test_05`/`test_06`) with deterministic Event barriers and faster intervals (`0.35s`/`0.20s`, keeping `eval_interval=2.0` default check). Verified: `.venv/bin/pytest -q` `126 passed in 19.72s`, `.venv/bin/python -W error::ResourceWarning -m unittest discover -s tests -q` `Ran 126 tests in 17.948s` (`OK`, `0` ResourceWarnings).
- [ ] **`R3.4` Reduce `dashboard/data_provider.py` (`2,154` LOC) & add shared read-only SQLite connection helper**
  * Files: `dashboard/data_provider.py`, `cognios_as_daemon.py` (shared WAL reader / TTL snapshot cleanup).
  * Action: Extract cohesive query modules or a single safe read-only WAL connection helper + batch/snapshot reader instead of repeating 14 ad-hoc `sqlite3.connect(...)` blocks across `2,154` lines.
- [ ] **`R3.5` Reduce OS Doctor 2-minute cold-start blind spot**
  * Files: `config.py`, `os_doctor/featuring.py`, `os_doctor/i_forest_predict.py`, `cognios_as_daemon.py`.
  * Action: Lower warmup requirement / poll interval reasonably (or pre-seed/score once contiguous ~30s L1 + ~4–6 L2 samples are available with clear warmup telemetry) instead of staying blind for 2 full minutes (`120` L1 + `24` L2 * 5s, checked every `120s`).
  * Verify: Daemon logs begin real Isolation Forest scoring within ~30–45s after startup cleanly.

### Phase R4 — Full End-to-End Live Health Verification ("Hale & Hearty" Exit Gate)
- [ ] **`R4.1` Run full local verification & live browser + DB + log end-to-end audit**
  * Verify `RUSTFLAGS="-D warnings" cargo test`, `maturin develop --release`, `.venv/bin/pytest -q`, `.venv/bin/python -W error::ResourceWarning -m unittest discover -s tests -q`, `overhead.py --ticks 40 --hotspots`, and GitHub Actions CI all pass (`0` failures, `0` skipped Rust/Python suites).
  * Launch `cognios_as_daemon.py` + `streamlit run dashboard/app.py` (`http://127.0.0.1:8501`), run cleanly through all 4 pages & dialogs in browser, verify `os_doctor.db` records healthy ticks, `optimization_events` never applies non-restorable user `nice` changes, BlackBox synthesis matches incident counts, and clean shutdown leaves zero orphan PIDs or dirty DB locks.

---

## 5. Deferred / Ambitious Park (Do NOT Implement Now — Pick Up Later)
> High-ambition alternatives intentionally parked here so we keep the codebase simple while preserving them cleanly for future roadmap sprints:

1. **`A1` — Removing Pure-Python `force_python_fallback()` Layer or Full Pure-Rust Daemon Rewrite:**
   * *Why parked:* Maintaining both Rust (`focusos_kernel`) and `1e-6` Python fallback currently doubles effort, but deleting Python fallbacks or rewriting daemon orchestration (`cognios_as_daemon.py` + Streamlit IPC) in pure Rust/Tokio right now would break cross-platform safety and stall stabilization.
   * *Pick up when:* After `R0`–`R4` complete and CI executes every Rust + Python test cleanly.

2. **`A2` — Consolidating All 4 SQLite DBs + Replacing Streamlit/PySide6 with FastAPI + WebSocket + React/Tauri:**
   * *Why parked:* Unifying `cognios_telemetry.db`, `blackbox/blackbox.db`, `os_doctor/alerts.db`, and `os_doctor.db` into a single storage schema plus replacing Streamlit reruns with push-based WebSockets is a multi-week UI/storage rewrite.
   * *Pick up when:* Product logic (`R1`) and telemetry honesty (`R2`) are rock solid and you want a standalone desktop/web product overhaul.

3. **`A3` — In-Memory Daemon Ring Buffers (`FocusWindowRingBuffer` / `e064841f` / `32e73be3`) & Full ML Dataset Retraining:**
   * *Why parked:* Eliminating steady-state `SELECT * FROM layer1_sys` in FocusOS/OS Doctor (`e064841f`) and re-collecting multi-host Linux traces to retrain the 7-class XGBoost model + validate `BackgroundHostRefitter` continual learning require clean telemetry first (`R1.2` + `R1.4`).
   * *Pick up when:* `R1` finishes — `e064841f` becomes a clean, low-risk next `P2` Jules task once CI covers everything.

4. **`A4` — Real Systemd User-Slice `cgroups v2` (`CPUWeight`/`IOWeight`) or `CAP_SYS_NICE` Helper Service:**
   * *Why parked:* Linux forbids unprivileged `nice` restoration (`+2 -> 0`). Unprivileged **systemd user slices / `cgroups v2`** or an opt-in `systemd` unit with `AmbientCapabilities=CAP_SYS_NICE` solves this cleanly, whereas ad-hoc `setpriority` hacks fail.
   * *Pick up when:* Ready to ship real production workload throttling beyond observability + `R1.1` safe guardrails.

5. **`A5` — Resuming High-Velocity Autonomous Jules/Stitch PRs Without Manual Triage:**
   * *Why parked:* Launching new Stitch PRs while CI skips Rust/`test_rust_*` and `HANDOFF.md` conflicts every branch guarantees manual rework.
   * *Pick up when:* `R0.4` (full CI) and `R0.5` pass and `HANDOFF.md` is updated post-merge instead of cross-branch edited inside PRs.

---

## 6. Execution & Handoff Log
| Date / Time (IST) | Tool | Step | Commit / Branch | Summary & Exact Verification Results |
| :--- | :--- | :--- | :--- | :--- |
| `2026-12-09 15:54` | Antigravity | Pre-Plan (`PR #15`) | `cbd5044` (`stitch/...86534f1d`) | Hardened PR #15 (cleared `HANDOFF.md` conflict, fixed `"CODING"` live-`/proc` test mutation, cut real `/proc` actuation latency `7.358 -> 0.937 ms`, `0.115 ms` rollback). Verified `14` Rust tests, `115` pytest/unittest, CI `48280469974` `SUCCESS`, `MERGEABLE`. |
| `2026-12-09 16:40` | Antigravity | Plan Created (`R0` Setup) | `main` (`6b90e7e`) | Audited 10 blockers + live browser/DB behavior, created `RECOVERY_PLAN.md` and updated `AGENTS.md` with cross-tool Codex/Antigravity handoff loop. |
| `2026-12-09 17:05` | Antigravity | `R1.1` (Unprivileged Nice Gate) | `main` (`ea0550e`) | Gated `allow_bg_depress` on `has_cap_sys_nice || (target_nice < 0 && !target_candidates.is_empty())` in `rust/focusos_kernel/src/actuation.rs` and `focusos/optimisation.py` so unprivileged `BROWSING` never creates irreversible user `nice` depression; added Rust+Python parity tests in `tests/test_rust_actuation_rollback.py`. Verified: `cargo test` `14 passed`, `.venv/bin/pytest -q` `115 passed`, `unittest` `Ran 115 tests` `OK`. |
| `2026-12-09 17:10` | Antigravity | `R1.2` (Doctor Confidence & Host Models) | `main` (`b2a9581`) | Added `sync_doctor_workload_from_state()` with `_doctor_workload_lock` in `cognios_as_daemon.py`, fixed `flag_anomaly()` in `os_doctor/i_forest_predict.py` to pass `workloads_cfg` to `load_available_models()`, updated `os_doctor/rule_diagnosis.py` + `os_doctor/llm_layer.py` to prefer/hot-reload verified `HOST_WORKLOADS` scalers, and added `test_07` in `tests/test_rust_calibrator_and_persistence.py`. Verified: `.venv/bin/pytest -q` `116 passed`. |
| `2026-12-09 17:13` | Antigravity | `R1.3` (`OS_DOCTOR_DB_PATH` & Health) | `main` (`9c80283`) | Confirmed canonical root `./os_doctor.db` across `config.py`, `os_doctor/os_doctor_db.py` (`resolve_os_doctor_db_path()`), `dashboard/data_provider.py` (`get_os_doctor_calibration_status()`, `get_daemon_status()`, `get_os_doctor_summary_stats()`), and `HANDOFF.md`; added `test_08` in `tests/test_rust_calibrator_and_persistence.py`. Verified: `.venv/bin/pytest -q` `117 passed`. |
| `2026-12-09 17:18` | Antigravity | `R1.4` (ML Override Gates) | `main` (`af71eeb`) | Added `_is_ml_promotion_grounded()` in `focusos/state_manager.py` gating noisy `GAMING`/`VIDEO_CALL` XGBoost overrides over idle, coding, compilation, and quiet-browser ticks without breaking WebRTC promotion or XGBoost feature parity; added `test_10` in `tests/test_rule_engine.py`. Verified: `.venv/bin/pytest -q` `118 passed`. |
| `2026-12-09 17:23` | Antigravity | `R1.5` (Daemon Shutdown & Crash Check) | `main` (`ba39ba8`) | Wired `stop_event` + DB error cleanup into `run_llm_daemon` & `cognios_as_daemon.py` (`t5`/`t6` join, `run_layer1_loop` finally cleanup), stopped missing/empty `journalctl` from flagging false crashes in `blackbox/heartbeat.py`, isolated BlackBox prune cooldowns per DB under `_prune_times_lock` in `blackbox/recorder.py`, and added `test_11` in `tests/test_time_parser_and_session_guards.py`. Verified: `.venv/bin/pytest -q` `119 passed`. |
| `2026-12-09 17:28` | Antigravity | `R1.6` (Runtime Config Overrides) | `main` (`3389c03`) | Synced `os.environ` & caches in `config.py` (`_apply_override_mapping`), wired dynamic `BLACKBOX_*_CRITICAL` thresholds into `notifier.py`, removed import-time Groq freezing in `blackbox/nl_query.py` + `os_doctor/llm_layer.py`, switched all 4 views + `dashboard/app.py` to `dp.render_live_fragment()` honoring `AUTO_REFRESH`, and added `test_09` in `tests/test_os_doctor_llm_layer.py`. Verified: `.venv/bin/pytest -q` `120 passed`. |
| `2026-12-09 17:32` | Antigravity | `R1.7` (NL Query & LLM Guards) | `main` (`3c60425`) | Fixed `blackbox/nl_query.py` off-topic regexes & locked concise `_chat_history`, added expiry-pruned cache & strict payload/float validation in `os_doctor/llm_layer.py`, and added `test_10` in `tests/test_os_doctor_llm_layer.py`. Phase `R1` complete! Verified: `.venv/bin/pytest -q` `121 passed`. |
| `2026-12-09 17:35` | Antigravity | `R2.1` (`ai_postmortem` Sync) | `main` (`R2.1`) | Added `sync_ai_postmortem_state()` in `dashboard/views/blackbox_view.py` + override reload in `get_ai_post_mortem()`, keeping executive incident counts synchronized with `Replay & Baselines` and clearing custom Q&A on scrub change; added `test_10` in `tests/test_blackbox_numpy_ttl_unification.py`. Verified: `.venv/bin/pytest -q` `122 passed`. |
| `2026-12-09 17:40` | Antigravity | `R2.2` (Cold-Start Z-Score Smoothing) | `main` (`9014561`) | Added synchronized `n < 120` warmup std floor + full-window dispersion smoothing across `blackbox/replay.py` and `rust/focusos_kernel/src/lib.rs` (`bb_compute_baseline`), preserving `n >= 120` parity while preventing `46.5σ` cold-start cliffs; added Cargo & `test_blackbox_parity.py:test_04`. Verified: `cargo test` `15 passed`, `maturin` `0` warnings, `.venv/bin/pytest -q` `123 passed`. |
| `2026-12-09 17:45` | Antigravity | `R2.3` (Extended Process Table) | `main` (`56fa24e`) | Added `dp.get_extended_processes_list(20)` & `system_overview.format_extended_process_label()` matching table count cleanly with `test_08` in `tests/test_unified_process_publisher.py`. Verified: `.venv/bin/pytest -q` `124 passed`. |
| `2026-12-09 17:48` | Antigravity | `R2.4` (Honest UI Status States) | `main` (`4a02582`) | Bound sidebar daemon pill (`render_sidebar_daemon_badge()`), replaced synthetic OS Doctor index & `"L4"` label with real `WARMING UP` / `NOMINAL` / `Host-Adapted` status, wired proportional `compute_cpu_time_split()`, and added `test_13` in `tests/test_os_doctor_baselines.py`. Phase `R2` complete! Verified: `.venv/bin/pytest -q` `125 passed`. |
| `2026-12-09 17:57` | Antigravity | `R3.1` (JSON-Only Forest Baselines) | `main` (`dde6bdb`) | Deleted 4 shipped `.joblib` binaries (`git rm`, shrunk `os_doctor/models/` `7.3M -> 2.0M`), switched `config.py`, `os_doctor/i_forest_train.py`, `os_doctor/i_forest_predict.py`, `os_doctor/models/manifest.json`, `requirements.txt`, `pyproject.toml`, `uv.lock`, docs & tests strictly to `iso_forest_*.json`. Verified: `.venv/bin/pytest -q` `125 passed` (`26.73s`), `unittest` `Ran 125 tests` (`24.811s`), `main.py --profile-overhead` `0.84 ms`, `uv lock --check` `0`. |
| `2026-12-09 18:00` | Antigravity | `R3.2` (Optional PySide6 Extra) | `main` (`7702792`) | Moved `PySide6>=6.7.0` to `[project.optional-dependencies].desktop` (`pyproject.toml`, `uv.lock`, `requirements.txt`), defaulted `main.py --ui` to `browser`, guarded missing `desktop` extra in `dashboard/desktop.py` + `main.py`, updated `install.sh` + docs, and added `test_07` in `tests/test_code_health.py`. Verified: `.venv/bin/pytest -q` `126 passed` (`26.55s`), `uv lock --check` `0`. |
| `2026-12-09 18:10` | Antigravity | `R3.3` (Speedups & ResourceWarnings) | `main` (`R3.3`) | Fixed `focusos/process_state.py:_db_clear` unclosed SQLite handle on `OperationalError`, parameterized `run_layer1_loop` `poll_interval`, and replaced `5.35s`/`4.35s` sleeps in `tests/test_unified_process_publisher.py` with Event barriers & fast cadences. Verified: `.venv/bin/pytest -q` `126 passed in 19.72s`, `.venv/bin/python -W error::ResourceWarning -m unittest discover -s tests -q` `Ran 126 tests in 17.948s` (`0` warnings). |
