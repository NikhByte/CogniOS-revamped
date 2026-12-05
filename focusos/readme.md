# FocusOS — Module Documentation

**Part of CogniOS | Adaptive Workload Classification and Linux Process Scheduling Engine**

---

## Table of Contents

1. [Module Overview](#1-module-overview)
2. [Workflow](#2-workflow)
3. [File Structure](#3-file-structure)
4. [Function Definitions](#4-function-definitions)
5. [Telemetry & 22-Feature Schema](#5-telemetry--22-feature-schema)
6. [Design Rationale & System Integration](#6-design-rationale--system-integration)
7. [Module Diagram](#7-module-diagram)
8. [Limitations](#8-limitations)

---

## 1. Module Overview

### What is FocusOS?

FocusOS is the **adaptive workload classification and scheduling layer** of CogniOS. Its responsibility is to infer *what kind of workload the user is actively running* from low-overhead Linux `/proc`, PSI, and `psutil` telemetry and dynamically adjust Linux `nice` priorities under CPU contention—while guaranteeing clean rollback when the workload changes or stops.

> Instead of: *"What app window is open?"*
> FocusOS asks: *"What workload is executing across the system right now?"*

### 7-Class Workload Taxonomy

| Workload | Description |
|----------|-------------|
| `IDLE` | Low CPU, RAM, disk, and network utilization with no dominant foreground activity |
| `CODING` | IDE/editor/language-server activity (`code`, `nvim`, `pycharm`, `rust-analyzer`), moderate CPU |
| `BROWSING` | Browser engines (`chrome`, `firefox`, `brave`) with bursty HTTP/network traffic |
| `VIDEO_CALL` | Real-time conferencing (`zoom`, `teams`, `discord`) with sustained bidirectional UDP/TCP streams |
| `COMPILATION` | Active compiler/build toolchains (`gcc`, `clang`, `rustc`, `cargo`, `make`, `ninja`) with high CPU & disk I/O |
| `GAMING` | Sustained game/rendering processes (`steam`, `proton`, `lutris`, game binaries) with high CPU/RAM load |
| `MEDIA_PROCESSING` | Audio/video transcoding or 3D rendering (`ffmpeg`, `blender`, `handbrake`, `obs`) |

---

## 2. Workflow

### Offline Supervised Training (`focusos/models/classifier.py`)

1. **Labeled 7-Class Telemetry Dataset (`collectors/focusos_training_data_v5.csv`)**: Contains balanced 22-feature rolling-window vectors across all 7 canonical workload classes.
2. **Portable Preprocessing (`JsonStandardScaler`, `JsonLabelEncoder`)**: Standardizes features with `StandardScaler` and persists `scaler.json`, `label_encoder.json`, and `feature_columns.json` alongside `xgboost_model.json` inside `focusos/models/models_saved/` (no Python pickle artifacts).
3. **Supervised XGBoost Classifier**: Fits a multi-class `XGBClassifier` (`multi:softprob`) verified with stratified cross-validation.

### Live Hybrid Inference & Priority Optimization

1. **Indexed Sliding Window (`sliding_window.py`)**: Reads the most recent 30-row window from `layer1_sys` in SQLite WAL mode.
2. **22-Feature Extraction (`feature_engineer.py` + `kernel.py`)**: Computes CPU, RAM, swap, network symmetry/variance, UDP/TCP ratio, disk I/O, process/thread counts, load average, context switches, PSI stalls, and process-activity flags—accelerated via the optional Rust PyO3 `focusos_kernel` extension with automatic pure-Python fallback.
3. **Hybrid Classification (`models/classifier.py` + `rules/rule_engine.py`)**: Combines XGBoost class probabilities with deterministic process-vocabulary attribution (`rules/process_vocab.py` & `attribution.py`).
4. **Safety-Gated Lifecycle (`state_manager.py`, `policy.py`, `optimisation.py`, `process_state.py`)**: Transitions through `SEARCHING -> CANDIDATE -> CONFIRMED -> RESTORING`, adjusts Linux `nice` values (`os.setpriority`) only under verified contention, and records original PID priorities in SQLite (`process_state.py`) for crash-safe rollback.

---

## 3. File Structure

```text
focusos/
├── __init__.py
├── attribution.py            # Per-process CPU/RAM workload bucket attribution
├── feature_engineer.py       # Rolling SQLite window -> 22-feature statistical vector
├── kernel.py                 # Rust PyO3 focusos_kernel bridge with pure-Python fallback
├── llm_explainer.py          # Natural-language explanation builder for live workload decisions
├── optimisation.py           # Safe Linux os.setpriority execution & priority rollback engine
├── policy.py                 # Per-workload nice priority targets & CPU contention gates
├── process_state.py          # Crash-safe SQLite persistence of modified PIDs & original nice values
├── sliding_window.py         # Indexed read-only SQLite WAL window reader (layer1_sys)
├── state_manager.py          # 4-state workload lifecycle machine (SEARCHING -> CANDIDATE -> CONFIRMED -> RESTORING)
├── models/
│   ├── classifier.py         # 7-class XGBoost trainer, WorkloadPredictor & predict_live_workload()
│   └── models_saved/
│       ├── feature_columns.json
│       ├── label_encoder.json
│       ├── scaler.json
│       └── xgboost_model.json
├── rules/
│   ├── __init__.py
│   ├── process_vocab.py      # Compiled regex process-bucket vocabulary (Rust RegexSet + Python fallback)
│   └── rule_engine.py        # Deterministic hybrid workload override & confidence fusion rules
└── readme.md
```

---

## 4. Function Definitions

### `sliding_window.py`

```python
def get_window_from_db(db_path: str = DB_PATH, limit: int = 30) -> pd.DataFrame
```

**Purpose:** Queries the latest `limit` rows from `layer1_sys` using an indexed read-only SQLite WAL connection and returns them ordered chronologically for statistical feature extraction.

---

### `feature_engineer.py`

```python
def extract_features(window_df: pd.DataFrame, cpu_cores: int | None = None) -> dict
def extract_features_from_db(db_path: str = DB_PATH, limit: int = 30, cpu_cores: int | None = None) -> dict | None
```

**Purpose:** Converts the rolling `layer1_sys` telemetry window into the 22-feature dictionary expected by `WorkloadPredictor`. Uses the Rust PyO3 `focusos_kernel` hot path when compiled, falling back transparently to `extract_features_py()`.

---

### `models/classifier.py`

```python
class WorkloadPredictor(models_dir: str | None = None)
def predict_live_workload(db_path: str = DB_PATH, window_limit: int = 30) -> dict | None
def train_xgboost_classifier(dataset_path: str = DATASET_PATH, models_dir: str = MODELS_DIR) -> dict
```

**Purpose:**
- `WorkloadPredictor`: Loads `xgboost_model.json`, `scaler.json`, `label_encoder.json`, and `feature_columns.json` from `focusos/models/models_saved/` and serves low-latency probability distributions and feature importances.
- `predict_live_workload`: Runs end-to-end hybrid inference (22-feature extraction + XGBoost probabilities + `rules/rule_engine.py` process attribution) and returns the active workload label, confidence, probabilities, and process attribution summary.
- `train_xgboost_classifier`: Trains and validates the 7-class XGBoost model from `collectors/focusos_training_data_v5.csv` and exports portable JSON artifacts.

---

### `rules/process_vocab.py` & `rules/rule_engine.py`

```python
def match_processes_batch(names: list[str]) -> list[str]
def evaluate_hybrid_workload(ml_result: dict, attribution: dict, features: dict) -> dict
```

**Purpose:** Classifies active process names into canonical buckets (`compiler`, `ide`, `browser`, `video_call`, `game`, `media`, `background`) and reconciles deterministic process evidence with XGBoost class probabilities.

---

### `state_manager.py`, `policy.py`, `optimisation.py` & `process_state.py`

```python
def apply_workload_policy(workload: str, confidence: float, cpu_percent: float) -> list[dict]
def restore_all_priorities() -> int
```

**Purpose:** Enforces persistence and CPU-contention gates before adjusting process `nice` levels via `os.setpriority`, logs optimization events for the Streamlit dashboard, and tracks every modified PID `(pid, create_time, original_nice)` in SQLite via `process_state.py` so original priorities are restored cleanly on transition or shutdown.

---

### `llm_explainer.py`

```python
def generate_explanation(prediction: str, confidence: float, top_features: dict) -> str
```

**Purpose:** Generates concise natural-language explanations summarizing why FocusOS selected the active workload and scheduling policy for display in `dashboard/views/focusos_view.py`.

---

## 5. Telemetry & 22-Feature Schema

FocusOS consumes telemetry collected by `collectors/layer1_system.py` and `collectors/layer2_process.py`:

```python
FEATURE_COLUMNS = [
    "cpu_mean",
    "cpu_max",
    "cpu_variance",
    "ram_mean",
    "ram_growth_rate",
    "swap_percent",
    "network_mean",
    "network_symmetry",
    "net_variance",
    "udp_tcp_ratio",
    "disk_io_mean",
    "process_count_mean",
    "thread_count_mean",
    "load_avg",
    "ctx_switches_per_core",
    "cpu_user_system_ratio",
    "psi_cpu_some",
    "psi_mem_some",
    "psi_io_some",
    "vscode_active",
    "browser_active",
    "compiler_active",
]
```

---

## 6. Design Rationale & System Integration

| Component | Integration Point |
|-----------|------------------|
| **Telemetry Collectors (`layer1_system.py`, `layer2_process.py`)** | FocusOS reads rolling system, PSI, and top-process snapshots from `cognios_telemetry.db` |
| **OS Doctor (`os_doctor/i_forest_predict.py`)** | Receives FocusOS's live workload classification (`idle`, `browsing`, `coding`, `gaming`) to select the matching Isolation Forest and `RobustScaler` baseline |
| **BlackBox (`blackbox/recorder.py`)** | Captures workload context alongside system metrics in the 30-minute circular flight buffer |
| **Unified Dashboard (`dashboard/views/focusos_view.py`)** | Displays active lifecycle state, 7-class probability radar, CPU/RAM attribution, and `nice` adjustment logs |

---

## 7. Module Diagram

```mermaid
graph TD
    subgraph Telemetry["1. Shared SQLite WAL Telemetry"]
        L1["collectors/layer1_system.py & layer2_process.py"] --> DB[("cognios_telemetry.db")]
    end

    subgraph Extraction["2. Windowing & 22-Feature Engineering"]
        DB --> SW["sliding_window.py (30-row window)"]
        SW --> FE["feature_engineer.py + kernel.py"]
    end

    subgraph Classification["3. Hybrid 7-Class Inference"]
        FE --> XGB["models/classifier.py (XGBoost JSON Model)"]
        DB --> ATTR["attribution.py + rules/process_vocab.py"]
        XGB --> RE["rules/rule_engine.py"]
        ATTR --> RE
    end

    subgraph Scheduling["4. Safety-Gated Scheduling & UI"]
        RE --> SM["state_manager.py & policy.py"]
        SM --> OPT["optimisation.py & process_state.py"]
        RE --> EXP["llm_explainer.py"]
        OPT --> UI["dashboard/views/focusos_view.py"]
        EXP --> UI
    end
```

---

## 8. Limitations

| Limitation | Description |
|------------|-------------|
| **Warm-Up Window** | FocusOS waits for sufficient `layer1_sys` telemetry samples before issuing high-confidence optimizations after daemon startup. |
| **Mixed Concurrent Workloads** | Running heavy simultaneous workloads (e.g., compiling while on a video call) splits resource signatures across classes; deterministic rule priorities resolve ambiguity conservatively. |
| **Unprivileged `nice` Bounds** | Negative `nice` boosts (`-5` to `-10`) require appropriate Linux `CAP_SYS_NICE` / `RLIMIT_NICE` permissions; without them, FocusOS gracefully throttles background noise (`+5` to `+7`) without failing. |
