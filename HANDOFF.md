# Project Handoff & Context

> **Handoff Rule:** Read this file **first** at the start of every run on `CogniOS-revamped`, verify live state (`git status --short`, `gh pr list`, `jules tasks list`), and update every section below before finishing the run. Only record directly observed commits, file paths, PR/task states, and post-edit test/benchmark results.
>
> **Last Updated:** `2026-12-09 15:52 IST` (reviewed, conflict-resolved, optimized & verified PR #15 / Jules task `86534f1d-da84-49f1-be1b-3c29f8b2bd9b` on branch `stitch/rust-batch-actuation-rollback-jm0-86534f1d-da84-49f1-be1b-3c29f8b2bd9b`, awaiting user merge approval)

## 1. Project Overview
* **Goal:** Build and continuously optimize **CogniOS** (`NikhByte/CogniOS-revamped`), a user-space Linux OS observability, workload classification/scheduling (**FocusOS**), anomaly detection (**OS Doctor**), and 30-minute forensic replay (**BlackBox**) platform, migrating hot telemetry/ML paths to GIL-free **Rust (PyO3)** while closing `google-labs-stitch[bot]` PRs from Jules v2 insights (`impact=HIGH` and `P1`/`P2` priorities first).
* **Tech Stack:** Python `>=3.11` (runtime venv `.venv` on Python 3.14), Rust + PyO3 (`maturin`, `abi3-py310` crate `rust/focusos_kernel`), SQLite (WAL mode), NumPy, Pandas, `scikit-learn==1.9.1`, `xgboost==3.4.1`, `joblib==1.6.0`, Streamlit, Plotly, PySide6, Groq (`groq`) & Gemini (`google-genai`), `/proc` + `/sys` + PSI Linux telemetry.
* **Current Phase:** Reviewing & hardening PR #15 (`stitch/rust-batch-actuation-rollback-jm0-86534f1d-da84-49f1-be1b-3c29f8b2bd9b`, Jules task `86534f1d-da84-49f1-be1b-3c29f8b2bd9b`) prior to user merge approval.

## 2. Completed Work (Done)
* **PRs #1, #3–#11 & Direct Rust Migrations (`d8500c3`..`8c08d4d`, `aabe057`):**
  * Unified `process_vocab.json`, added GIL release + zero-copy packed buffers in `rust/focusos_kernel/src/lib.rs`, migrated OS Doctor feature engineering (`engineer_os_doctor_sys_rs`) & Isolation Forest traversal (`RustIsolationForest::from_json_file` with `iso_forest_{idle,browsing,coding,gaming}.json` + `manifest.json` JSON SHA-256 verification), migrated BlackBox replay analysis (`blackbox_analyze_metrics_rs`), eliminated runtime `joblib.load()` on startup, wired `maturin develop --release` into `install.sh`, and unified unittest discovery across `tests/test_focusos_7class_rust.py`.
* **Live Device Verification (verified on `main` @ `aabe057`):**
  * Verified `cognios_as_daemon.py` + `streamlit run dashboard/app.py` (`http://127.0.0.1:8501`) end-to-end across all 6 dashboard pages (`System Overview`, `OS Doctor AI`, `FocusOS Engine`, `BlackBox Recorder`, `Config`, `Help`) with SQLite WAL telemetry collection, FocusOS warmup, and OS Doctor anomaly scoring with zero tracebacks or daemon log errors.
* **PR #2 Closed & PR #12 Hardened/Merged (`76d3022`, CI run `48039956480` `success`):**
  * Closed obsolete PR #2 cleanly (`gh pr close 2`).
  * Merged Jules task `397fea52-c980-4f10-ab05-3550921a0dba` / [PR #12](https://github.com/NikhByte/CogniOS-revamped/pull/12) (*Rust `/proc`+`/sys` Layer 1 telemetry collector, Mutex deltas, and atomic snapshot cache* in `rust/focusos_kernel/src/telemetry.rs`, `collectors/layer1_system.py`, `cognios_as_daemon.py`, `dashboard/data_provider.py`, `tests/test_layer1_rust_snapshot_cache.py`), hardened with `os.sysconf("SC_PAGE_SIZE")` swap scaling, `_SNAPSHOT_LOCK`, and `#[cfg(test)]` `SWAP_PAGE_BYTES`.
* **PR #13 (`61dde21`) Merged & Hardened on `main` (`4111979`, Jules task `c236565e-e23c-46d3-a668-cde454924f0a`):**
  * Merged [PR #13](https://github.com/NikhByte/CogniOS-revamped/pull/13) (`state: MERGED`, `0` open PRs): added `RustRollingIQRCalibrator`, `evaluate_kernel_guardrails_rs`, and `RustKernelGuardrailEvaluator` in `rust/focusos_kernel/src/os_doctor_core.rs`, WAL-hardened `os_doctor_host_reservoir` (`<= 1024`/workload) & `os_doctor_calibrator_state` tables, `BackgroundHostRefitter` (256-tick background refit & atomic swap), atomic model/manifest export in `os_doctor/i_forest_train.py`, coupled CPU+NVMe cold-start synthesis in `os_doctor/os_doctor_db.py`, and `tests/test_rust_calibrator_and_persistence.py`.
  * Applied 3 hardening fixes in commit `4111979`:
    1. Added `OS_DOCTOR_HOST_MODELS_DIR` / `HOST_WORKLOADS` (`os_doctor/host_models/`, gitignored in `.gitignore`) in `config.py` and `os_doctor/i_forest_predict.py` so default runtime refits never overwrite shipped git-tracked `os_doctor/models/*` files, while `load_available_models()` prefers valid host-adapted models and falls back cleanly.
    2. Added `persist_host_tick_and_calibrator_state(...)` in `os_doctor/os_doctor_db.py` + `_persist_lock` / `_snapshot_calibrator_payload` in `RollingIQRCalibrator` so reservoir append + calibrator upsert commit in one serialized WAL transaction.
    3. Wrapped `flag_anomaly()` polling loop in `finally: refitter.wait_for_pending(timeout=10.0)` and added `test_06_host_models_dir_override_and_serialized_tick_persistence`.
* **PR #14 Merged & Hardened on `main` (`d4260b8`, Jules task `246134e6-28ef-4de8-a298-2aa79d7b9300`):**
  * Merged [PR #14](https://github.com/NikhByte/CogniOS-revamped/pull/14) (`state: MERGED`; CI runs `48146822579` & `48146811516` `SUCCESS`): added `RustProcScanner` in `rust/focusos_kernel/src/proc_scanner.rs`, wired `ProcessSnapshotPublisher`/`ProcessMonitor`, and hardened `f039971` down to **`5.507 ms`** median on 649 live PIDs (`13.60x` speedup).
* **SQLite Connection Leak Fixes on `main` (`c1cd95f`):**
  * Wrapped all unguarded `sqlite3.connect` calls in `dashboard/data_provider.py` and `dashboard/views/focusos_view.py` with `contextlib.closing(...)`, eliminating all 40 `cProfile`/`data_provider` `ResourceWarning`s during test discovery.
* **Live Browser + Multi-Agent Verification on `main` (`c1cd95f`):**
  * Verified `cognios_as_daemon.py` + `streamlit run dashboard/app.py` (`http://127.0.0.1:8501`) end-to-end across all 4 pages and both modals via browser & verification subagents (zero UI exceptions/console errors, WAL active across telemetry DBs; noted unprivileged `BROWSING` `nice 0 -> +2` non-restorability, `FocusOS conf: 0.0` calibration starvation, and `ai_postmortem` fragment caching bugs for follow-up).
* **Reviewed, Hardened & Optimized PR #15 (`950cad01`, Jules task `86534f1d-da84-49f1-be1b-3c29f8b2bd9b`, `OPEN` & awaiting merge approval):**
  * Added `rust/focusos_kernel/src/actuation.rs` (using locked `libc 0.2.191`) and exported `discover_policy_candidates_rs`, `apply_policy_batch_rs`, and `restore_batch_rs` (all GIL-released via `py.allow_threads`) in `rust/focusos_kernel/src/lib.rs`, wired `focusos/optimisation.py` (`_can_use_rust_actuation()`) and `focusos/process_state.py` (`_can_use_rust_rollback()`), and added `tests/test_rust_actuation_rollback.py`.
  * **Local Review Findings & Fixes on PR #15 branch:** Merged `main` (`c1cd95f`) to clear the `HANDOFF.md` conflict; eliminated a live-`/proc` `"CODING"` mutation bug in `tests/test_rust_actuation_rollback.py` (`test_02`, `test_05`) using isolated `"TEST_TARGET"` workload on target child PIDs; added `#[cfg(all(test, target_os = "linux"))]` guard on `read_pid_stat` in `actuation.rs`; added end-to-end `optimisation.apply_policy()` + double-call baseline preservation + `restore_workload_state()`, non-root `AccessDenied` rollback, truncated `comm >= 15` cmdline resolution (`jetbrains-pycha`), `bg_nice` skip parity, and concurrent GIL-release thread tests; and optimized Linux `/proc` candidate discovery from **`7.358 ms`** (original bot code on real 416-PID host) -> **`0.937 ms`** median actuation (`0.115 ms` rollback) using `opendir`/`dirfd` + `fstatat`/`openat` stack buffers, borrowed `stat` parsing, skipping redundant `/proc/<pid>/status` reads when `st_uid != 0`, `need_bg` filtering, `LIVE_PROC_META_CACHE` (`RwLock`), and a warm `RealProcPool`.
* **Audited Remaining `P2 | impact=MEDIUM` Candidates on `main`:**
  * `9636c8c5` (BlackBox Rust/TTL caching) and `443e6326` (JSON vocab/Rust scoring/`inplace_predict`) are largely already implemented.
  * `e064841f` / `32e73be3` (in-memory daemon ring buffers serving live FocusOS `predict_live_workload()` and OS Doctor `flag_anomaly()` windows in `cognios_as_daemon.py` without steady-state SQLite `SELECT`s) remain as the follow-up `P2` target once `86534f1d` merges.
* **Key Decisions Made:**
  * Always extend the single `rust/focusos_kernel` crate (never create duplicate crates) with `py.allow_threads` and pure-Python `1e-6` parity fallbacks (`force_python_fallback()`).
  * Always use Jules v2 CLI (`/home/nikhil/.local/bin/jules`, `-w fd003580-c895-41e9-82af-e5f111ff8959` for `Cognios_revamped`), NEVER legacy v1 `create_session`, and NEVER overwrite BeamShare's default workspace (`8fdf6848-6cd4-4aa1-9182-58024e5d82e4`).
  * Prior to merging any Stitch PR, review full diff + test locally; comment in natural language as `@NikhByte` if ambiguous, fix minor issues directly, and always explain changes to the user before merging.

## 3. Current State & Blockers
* **Working (PR #15 branch `stitch/rust-batch-actuation-rollback-jm0-86534f1d-da84-49f1-be1b-3c29f8b2bd9b` merged with `main` @ `c1cd95f`, `.venv` rebuilt):**
  * `RUSTFLAGS="-D warnings" cargo test --manifest-path rust/focusos_kernel/Cargo.toml`: **`14 passed; 0 failed`** (`0.02s`, `0` warnings).
  * `maturin develop --release`: **`0` compiler warnings** (`focusos-kernel-0.1.0`).
  * `PYTHONPATH=. .venv/bin/pytest -q`: **`115 passed, 1 warning in 27.09s`** (external `google/genai/types.py:42` `DeprecationWarning` only).
  * `PYTHONPATH=. .venv/bin/python -W default::ResourceWarning -m unittest discover -s tests -q`: **`Ran 115 tests in 25.608s`, `OK`** (`2` `<sys>:0` interpreter-exit `ResourceWarning`s remain).
  * `PYTHONPATH=. .venv/bin/python overhead.py --ticks 40 --hotspots`: `os_doctor` mean `0.438 ms` (`p95 0.537 ms`, `max 0.602 ms`), `focusos` mean `0.772 ms` (`p95 0.655 ms`, `max 12.821 ms`), `blackbox` mean `0.028 ms` (`p95 0.041 ms`, `max 0.052 ms`), `[focusos-overhead]` `rust_active=True | 47.0x speedup` (`0.092 ms`, `50k-SQLite e2e=0.170 ms`).
  * Live 12-child `/proc` benchmark: `apply_policy_batch_rs` median **`0.937 ms`**, `restore_batch_rs` median **`0.115 ms`**.
* **Active / In-Progress:**
  * **1 open GitHub PR:** [PR #15](https://github.com/NikhByte/CogniOS-revamped/pull/15) (hardened & conflict-resolved; awaiting user approval to merge into `main`). Jules task `86534f1d-da84-49f1-be1b-3c29f8b2bd9b` is `COMPLETED`.
* **Constraints / Gotchas:**
  * `tests/test_code_health.py` forbids SQLite connections, network calls, and `sklearn.fit()` at module import time in non-test `.py` files, and requires all non-test `.py` modules to remain reachable from the 6 `ENTRYPOINTS` (`main.py`, `cognios_as_daemon.py`, `dashboard/app.py`, `os_doctor/os_doctor_db.py`, `os_doctor/i_forest_train.py`, `focusos/models/classifier.py`).
  * `.venv` `.so` (`focusos_kernel`) must be rebuilt with `PATH="$HOME/.cargo/bin:$PATH" VIRTUAL_ENV="$PWD/.venv" .venv/bin/maturin develop --release --manifest-path rust/focusos_kernel/Cargo.toml` after any Rust changes or branch switches.
  * Pruned heavy packages (`sqlalchemy`, `matplotlib`, `seaborn`, `umap`) must remain absent (enforced in `.github/workflows/code-health.yml`).
  * `jules tasks create` rejects a `"solution"` JSON field (`400 VALIDATION_FAILED`); include implementation context inside `"description"`, targeting workspace `fd003580-c895-41e9-82af-e5f111ff8959` and Goal `CaI3DGnZRLs`.
  * Known follow-up bugs identified during audit/live browser check: `.github/workflows/code-health.yml` only runs 5 of 16 test files and skips `cargo test`; `pyproject.toml` lacks pytest `pythonpath = ["."]`; unprivileged FocusOS `BROWSING` (`bg_nice=2`) depresses processes it cannot restore; `FocusOS conf: 0.0` outside `CONFIRMED` starves `RollingIQRCalibrator`; `blackbox_view.py` caches `ai_postmortem` across fragment ticks.

## 4. Next Steps (Immediate TODOs)
1. **Merge PR #15 into `main` (on user go-ahead):** Confirm CI passes on the updated PR #15 commit, merge PR #15 into `main`, delete the remote/local Stitch branch, pull `main`, and verify `.venv` stays synced on `main`.
2. **Launch next `P2 | impact=MEDIUM` ring-buffer task once PR #15 merges:** Launch `e064841f` / `32e73be3` (`FocusWindowRingBuffer` in `rust/focusos_kernel` + zero-SQLite-`SELECT` daemon window ticks in `cognios_as_daemon.py`) via `jules tasks create -w fd003580-c895-41e9-82af-e5f111ff8959`, and address the highest-impact CI/runtime bugs (`code-health.yml` + `pyproject.toml` + `FocusOS` unprivileged `nice` guard / `ai_postmortem` staleness).
3. **Maintain `HANDOFF.md`:** Keep updating `HANDOFF.md` after every verified change or PR merge.

## 5. File Map (Important Files Only)
* `HANDOFF.md` - Live project handoff, status, blockers, verified test metrics, and next TODOs (check first & update every run).
* `AGENTS.md` - Workspace rules enforcing checking/maintaining `HANDOFF.md`, Jules v2 workspace ID, code-health invariants, and pre-merge workflow.
* `main.py` - CLI entry point (`--ui desktop|browser`, `--profile-overhead`) launching daemon/dashboard/profiler.
* `cognios_as_daemon.py` - Multi-threaded background telemetry/ML daemon (`t1..t6`: Layer 1, Layer 2, FocusOS rule engine, OS Doctor `flag_anomaly`, LLM daemon, notifier).
* `config.py` - Central absolute paths (`BASE_DIR`, `DB_PATH`, `OS_DOCTOR_DB_PATH`, `OS_DOCTOR_MODELS_DIR`, `OS_DOCTOR_HOST_MODELS_DIR`), `WORKLOADS`, `HOST_WORKLOADS`, thresholds, and hot-reload overrides.
* `db.py` - Core SQLite WAL schema & helpers for `cognios_telemetry.db` (`layer1_sys`, `layer2_proc`, `workload_events`, `optimization_events`).
* `rust/focusos_kernel/Cargo.toml` & `rust/focusos_kernel/src/lib.rs` - Unified PyO3 Rust kernel entry point exporting FocusOS, OS Doctor, BlackBox, and Layer 1 symbols.
* `rust/focusos_kernel/src/telemetry.rs` - Pure-Rust Linux `/proc` & `/sys` parser, `Mutex` monotonic deltas, and atomic Layer 1 snapshot cache.
* `rust/focusos_kernel/src/proc_scanner.rs` - Single-pass GIL-released `RustProcScanner` (`/proc/<pid>/stat`, `/proc/<pid>/status`, `(pid, starttime)` peaks, top-5 RAM FD count, chunked worker scan).
* `rust/focusos_kernel/src/actuation.rs` - GIL-released Linux `/proc` batch process candidate discovery (`discover_policy_candidates_rs`, `RealProcPool`, `RwLock` metadata cache), batch actuation (`apply_policy_batch_rs`), and `starttime_ticks`/create_time-guarded rollback (`restore_batch_rs`).
* `rust/focusos_kernel/src/os_doctor_core.rs` - Rust `RustRollingIQRCalibrator`, `evaluate_kernel_guardrails_rs`, and `RustKernelGuardrailEvaluator` with PyO3 bindings and unit tests.
* `collectors/layer1_system.py`, `collectors/layer2_process.py`, `collectors/process_monitor.py` - System & process collectors, shared `UnifiedProcessPublisher`/`ProcessMonitor`, and Python fallback paths.
* `focusos/kernel.py`, `focusos/feature_engineer.py`, `focusos/models/classifier.py`, `focusos/rules/rule_engine.py`, `focusos/rules/process_vocab.json`, `focusos/optimisation.py` - FocusOS Rust bridge (`force_python_fallback()`), 7-class XGBoost + rule attribution, shared vocabulary, and priority scheduling.
* `os_doctor/featuring.py`, `os_doctor/os_doctor_db.py`, `os_doctor/i_forest_train.py`, `os_doctor/i_forest_predict.py`, `os_doctor/alerts_db.py`, `os_doctor/llm_layer.py`, `os_doctor/rule_diagnosis.py` - OS Doctor 24-feature pipeline, host reservoir & calibrator SQLite persistence, `BackgroundHostRefitter`, `JsonIsolationForest`, stateful/stateless kernel guardrails, and Groq/rule alerts.
* `os_doctor/models/manifest.json` - Pinned sklearn version & SHA-256 integrity manifest for shipped `.joblib`/`.json` models and `scaler_*.json` baselines (`os_doctor/host_models/` stores gitignored runtime host refits).
* `blackbox/recorder.py`, `blackbox/replay.py`, `blackbox/heartbeat.py`, `blackbox/nl_query.py` - 30-minute circular flight recorder, Z-score/event-chain replay, heartbeat, and forensic queries.
* `dashboard/app.py` & `dashboard/data_provider.py` - Unified Streamlit dashboard & TTL-cached DB/snapshot data provider (`dashboard/views/*.py`).
* `overhead.py` - Unified latency & `cProfile` benchmark harness (`os_doctor`, `focusos`, `blackbox`, `[focusos-overhead]`).
* `tests/test_rust_proc_scanner.py`, `tests/test_rust_actuation_rollback.py`, `tests/test_rust_calibrator_and_persistence.py` & `tests/test_code_health.py` - Rust `/proc` scanner, batch actuation/rollback, calibrator/persistence, and import/reachability code-health suites.
* `install.sh` & `.github/workflows/code-health.yml` - Setup script (builds `rust/focusos_kernel` via `maturin`) and CI test/health gate.
* `.env.example` & `pyproject.toml` & `requirements.txt` - Environment configuration template (`GROQ_API_KEY`, etc.) and Python dependency definitions.
