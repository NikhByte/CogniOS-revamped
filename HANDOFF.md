# Project Handoff & Context

> **Handoff Rule:** Read this file **first** at the start of every run on `CogniOS-revamped`, verify live state (`git status --short`, `gh pr list`, `jules tasks list`), and update every section below before finishing the run. Only record directly observed commits, file paths, PR/task states, and post-edit test/benchmark results.
>
> **Last Updated:** `2026-12-09 00:57 IST` (hardened PR #13 merge @ `4111979` + handoff/rules commit on `main`)

## 1. Project Overview
* **Goal:** Build and continuously optimize **CogniOS** (`NikhByte/CogniOS-revamped`), a user-space Linux OS observability, workload classification/scheduling (**FocusOS**), anomaly detection (**OS Doctor**), and 30-minute forensic replay (**BlackBox**) platform, migrating hot telemetry/ML paths to GIL-free **Rust (PyO3)** while closing `google-labs-stitch[bot]` PRs from Jules v2 insights (`impact=HIGH` and `P1`/`P2` priorities first).
* **Tech Stack:** Python `>=3.11` (runtime venv `.venv` on Python 3.14), Rust + PyO3 (`maturin`, `abi3-py310` crate `rust/focusos_kernel`), SQLite (WAL mode), NumPy, Pandas, `scikit-learn==1.9.1`, `xgboost==3.4.1`, `joblib==1.6.0`, Streamlit, Plotly, PySide6, Groq (`groq`) & Gemini (`google-genai`), `/proc` + `/sys` + PSI Linux telemetry.
* **Current Phase:** Continuous Rust migration & PR loop (`P1` insights all merged & hardened on `main` through PR #13 @ `4111979`; **`P2 | impact=MEDIUM` unified `/proc/<pid>` Rust scanner task `246134e6-28ef-4de8-a298-2aa79d7b9300` is `ACTIVE` in Jules**).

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
* **Launched Next `P2 | impact=MEDIUM` Rust Task (`246134e6-28ef-4de8-a298-2aa79d7b9300`):**
  * Assessment `effec72a-32ba-5d2d-9ed4-b130dd098796` / Insight `5221408b-2db9-49c0-b30f-28c364ba9973`: offload single-pass `/proc/<pid>/stat`, `/proc/<pid>/status`, and top-5 RAM `/proc/<pid>/fd` scanning + rolling 5-tick `(pid, starttime)` peak tracking into `rust/focusos_kernel` under `py.allow_threads`.
* **Key Decisions Made:**
  * Always extend the single `rust/focusos_kernel` crate (never create duplicate crates) with `py.allow_threads` and pure-Python `1e-6` parity fallbacks (`force_python_fallback()`).
  * Always use Jules v2 CLI (`/home/nikhil/.local/bin/jules`, `-w fd003580-c895-41e9-82af-e5f111ff8959` for `Cognios_revamped`), NEVER legacy v1 `create_session`, and NEVER overwrite BeamShare's default workspace (`8fdf6848-6cd4-4aa1-9182-58024e5d82e4`).
  * Prior to merging any Stitch PR, review full diff + test locally; comment in natural language as `@NikhByte` if ambiguous, fix minor issues directly, and always explain changes to the user before merging.

## 3. Current State & Blockers
* **Working (`main` @ `4111979`, plus committed `HANDOFF.md`/`AGENTS.md`):**
  * `cargo test --manifest-path rust/focusos_kernel/Cargo.toml`: **`7 passed; 0 failed`** (`0.01s`, `0` warnings).
  * `maturin develop --release`: **`0` compiler warnings** (`focusos-kernel-0.1.0`).
  * `PYTHONPATH=. .venv/bin/pytest -q`: **`106 passed, 1 warning in 27.88s`** (external `google/genai/types.py:42` `DeprecationWarning` only).
  * `PYTHONPATH=. .venv/bin/python -m unittest discover -s tests -q`: **`Ran 106 tests in 25.864s`, `OK`**.
  * `PYTHONPATH=. .venv/bin/python overhead.py --ticks 40 --hotspots`: `os_doctor` mean `0.487 ms` (P95 `0.621 ms`, max `0.824 ms`), `focusos` mean `0.868 ms` (P95 `0.943 ms`), `blackbox` mean `0.028 ms` (P95 `0.037 ms`), `[focusos-overhead]` `rust_active=True | 49.2x speedup` (`0.096 ms`).
* **Active / In-Progress:**
  * `0` open GitHub PRs currently; Jules task **`246134e6-28ef-4de8-a298-2aa79d7b9300`** (`ACTIVE`) is generating the unified `/proc/<pid>` Rust scanner PR from `effec72a`.
* **Constraints / Gotchas:**
  * `tests/test_code_health.py` forbids SQLite connections, network calls, and `sklearn.fit()` at module import time in non-test `.py` files, and requires all non-test `.py` modules to remain reachable from the 6 `ENTRYPOINTS` (`main.py`, `cognios_as_daemon.py`, `dashboard/app.py`, `os_doctor/os_doctor_db.py`, `os_doctor/i_forest_train.py`, `focusos/models/classifier.py`).
  * `.venv` `.so` (`focusos_kernel`) must be rebuilt with `PATH="$HOME/.cargo/bin:$PATH" VIRTUAL_ENV="$PWD/.venv" .venv/bin/maturin develop --release --manifest-path rust/focusos_kernel/Cargo.toml` after any Rust changes or branch switches.
  * Pruned heavy packages (`sqlalchemy`, `matplotlib`, `seaborn`, `umap`) must remain absent (enforced in `.github/workflows/code-health.yml`).
  * `jules tasks create` rejects a `"solution"` JSON field (`400 VALIDATION_FAILED`); include implementation context inside `"description"`, targeting workspace `fd003580-c895-41e9-82af-e5f111ff8959` and Goal `CaI3DGnZRLs`.
  * Legacy note: `ResourceWarning: unclosed database` still appears occasionally under `unittest` outside `test_rust_calibrator_and_persistence.py` (audit & close if encountered).

## 4. Next Steps (Immediate TODOs)
1. **Monitor Jules task `246134e6-28ef-4de8-a298-2aa79d7b9300` & open PR:** Check `jules tasks list -w fd003580-c895-41e9-82af-e5f111ff8959` and `gh pr list --repo NikhByte/CogniOS-revamped --state open`. Once its PR opens, inspect full diff, build/test locally (`cargo test`, `maturin develop --release`, `pytest`, `unittest`, `overhead.py`), fix minor issues or comment as `@NikhByte`, and **explain to the user before merging**.
2. **Verify CI on `4111979` + `HANDOFF.md` push:** Confirm GitHub Actions `Code Health & Baseline Tests` completes cleanly on `main`.
3. **Evaluate next `P2 | impact=MEDIUM` Rust/perf candidates once `246134e6` merges:** Inspect whether remaining assessments (`950cad01` stateful Rust batch actuation / `bc59f055` cgroup v2 delegation / `443e6326` Rust fusion scoring / `9636c8c5` BlackBox edge gaps) still have unimplemented gains on `main`, and launch the next task via `jules tasks create`. Update `HANDOFF.md` before ending every run.

## 5. File Map (Important Files Only)
* `HANDOFF.md` - Live project handoff, status, blockers, verified test metrics, and next TODOs (check first & update every run).
* `AGENTS.md` - Workspace rules enforcing checking/maintaining `HANDOFF.md`, Jules v2 workspace ID, code-health invariants, and pre-merge workflow.
* `main.py` - CLI entry point (`--ui desktop|browser`, `--profile-overhead`) launching daemon/dashboard/profiler.
* `cognios_as_daemon.py` - Multi-threaded background telemetry/ML daemon (`t1..t6`: Layer 1, Layer 2, FocusOS rule engine, OS Doctor `flag_anomaly`, LLM daemon, notifier).
* `config.py` - Central absolute paths (`BASE_DIR`, `DB_PATH`, `OS_DOCTOR_DB_PATH`, `OS_DOCTOR_MODELS_DIR`, `OS_DOCTOR_HOST_MODELS_DIR`), `WORKLOADS`, `HOST_WORKLOADS`, thresholds, and hot-reload overrides.
* `db.py` - Core SQLite WAL schema & helpers for `cognios_telemetry.db` (`layer1_sys`, `layer2_proc`, `workload_events`, `optimization_events`).
* `rust/focusos_kernel/Cargo.toml` & `rust/focusos_kernel/src/lib.rs` - Unified PyO3 Rust kernel entry point exporting FocusOS, OS Doctor, BlackBox, and Layer 1 symbols.
* `rust/focusos_kernel/src/telemetry.rs` - Pure-Rust Linux `/proc` & `/sys` parser, `Mutex` monotonic deltas, and atomic Layer 1 snapshot cache.
* `rust/focusos_kernel/src/os_doctor_core.rs` - Rust `RustRollingIQRCalibrator`, `evaluate_kernel_guardrails_rs`, and `RustKernelGuardrailEvaluator` with PyO3 bindings and unit tests.
* `collectors/layer1_system.py`, `collectors/layer2_process.py`, `collectors/process_monitor.py` - System & process collectors, shared `UnifiedProcessPublisher`/`ProcessMonitor`, and Python fallback paths.
* `focusos/kernel.py`, `focusos/feature_engineer.py`, `focusos/models/classifier.py`, `focusos/rules/rule_engine.py`, `focusos/rules/process_vocab.json`, `focusos/optimisation.py` - FocusOS Rust bridge (`force_python_fallback()`), 7-class XGBoost + rule attribution, shared vocabulary, and priority scheduling.
* `os_doctor/featuring.py`, `os_doctor/os_doctor_db.py`, `os_doctor/i_forest_train.py`, `os_doctor/i_forest_predict.py`, `os_doctor/alerts_db.py`, `os_doctor/llm_layer.py`, `os_doctor/rule_diagnosis.py` - OS Doctor 24-feature pipeline, host reservoir & calibrator SQLite persistence, `BackgroundHostRefitter`, `JsonIsolationForest`, stateful/stateless kernel guardrails, and Groq/rule alerts.
* `os_doctor/models/manifest.json` - Pinned sklearn version & SHA-256 integrity manifest for shipped `.joblib`/`.json` models and `scaler_*.json` baselines (`os_doctor/host_models/` stores gitignored runtime host refits).
* `blackbox/recorder.py`, `blackbox/replay.py`, `blackbox/heartbeat.py`, `blackbox/nl_query.py` - 30-minute circular flight recorder, Z-score/event-chain replay, heartbeat, and forensic queries.
* `dashboard/app.py` & `dashboard/data_provider.py` - Unified Streamlit dashboard & TTL-cached DB/snapshot data provider (`dashboard/views/*.py`).
* `overhead.py` - Unified latency & `cProfile` benchmark harness (`os_doctor`, `focusos`, `blackbox`, `[focusos-overhead]`).
* `tests/test_rust_calibrator_and_persistence.py` & `tests/test_code_health.py` - End-to-end Rust calibrator/guardrail/persistence tests and import/reachability code-health gate.
* `install.sh` & `.github/workflows/code-health.yml` - Setup script (builds `rust/focusos_kernel` via `maturin`) and CI test/health gate.
* `.env.example` & `pyproject.toml` & `requirements.txt` - Environment configuration template (`GROQ_API_KEY`, etc.) and Python dependency definitions.
