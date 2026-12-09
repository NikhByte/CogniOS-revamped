# OSDoctor

**Real-Time Intelligent Operating System Monitoring & Anomaly Detection System**

## Project Documentation

## 1. Introduction

OSDoctor is an intelligent observability system that continuously monitors operating system telemetry, detects abnormal system behavior using machine learning (Isolation Forest), identifies the likely root cause using a local LLM engine (Ollama Gemma 2b), and explains issues in clear natural language. Its objective is to answer the question: *"Why is my laptop slow right now?"*

---

## 2. Objectives

- Monitor real-time system and process telemetry.
- Detect system anomalies automatically using Isolation Forest ML with an explicit decision threshold (`score <= -0.1`).
- Identify root causes of system performance degradation (CPU spikes, memory leaks, high swap, disk I/O bottlenecks).
- Explain technical system faults in simple, human-readable language.
- Provide dynamic AI confidence ratings (50% – 99%) and actionable remediation steps.
- Present live metrics and diagnostic feeds in a Streamlit dashboard.

---

## 3. System Architecture

```text
CogniOS Telemetry Collector
        │
        ▼
OSDoctor Data Extraction (featuring.py)
        │
        ▼
Feature Vector (System + Process Metrics)
        │
        ▼
Isolation Forest Predictor (i_forest_predict.py)
        │
        ├── Score > -0.1 (Normal System State)
        │      │
        │      ▼
        │   Continue Monitoring
        │
        └── Score <= -0.1 (Anomaly Detected)
               │
               ▼
         alerts.db (alerts table)
               │
               ▼
        LLM Explanation & Rule Fallback Layer (llm_layer.py)
        [Groq / Gemini / Ollama | Offline Fallback: rule_diagnosis.py]
               │
               ▼
         alerts.db (diagnoses table)
               │
               ▼
      Streamlit Dashboard (os_doctor_view.py)
```

---

## 4. File Structure

```text
os_doctor/
├── __init__.py           # Marks the directory as a Python package
├── alerts_db.py          # SQLite WAL alerts persistence layer
├── featuring.py          # 24 Linux /proc & PSI features, RobustScaler & warm-up checks
├── os_doctor_db.py       # sqlite3 Linux training collector & baseline seeder for WORKLOADS[0..3]
├── i_forest_train.py     # Validated sqlite3 IsolationForest + RobustScaler training (>= 256 rows)
├── i_forest_predict.py   # Workload-aware inference, RollingIQRCalibrator & guardrail fusion
├── llm_layer.py          # Groq / Gemini / Ollama diagnosis writer with rule_diagnosis fallback
├── rule_diagnosis.py     # Deterministic IQR baseline-deviation Linux diagnosis engine
├── models/               # Shipped iso_forest_<workload>.json & scaler_<workload>.json (0..3)
└── README.md             # Module overview and architecture guide
```

# `featuring.py`

This module bridges transactional database storage and in-memory multi-dimensional feature calculations. It queries the running SQLite telemetry database in WAL mode, verifies active daemon session warm-up (`_has_warmed_up_session`), extracts historical sliding windows, and computes the 24 Linux `/proc` and PSI features for anomaly detection.

---

### 1. `extract_and_engineer_system`

- **Description:** Queries the SQLite database safely in WAL mode to extract the latest rolling historical sliding window of system telemetry rows.
- **Input:**
  - `db_path` (str): Path to the centralized SQLite database.
  - `window_size` (int): Number of historical rows to fetch (default: 120 samples / 2 minutes).
- **Output:** `sys_vec` (pd.DataFrame): Single-row vector containing rolling averages, gradients, and kernel pressure telemetry metrics.

---

### 2. `extract_and_engineer_processes`

- **Description:** Queries process telemetry to extract historical sliding windows of top process CPU, RAM, file-descriptor, and thread metrics.
- **Input:**
  - `db_path` (str): Path to centralized SQLite database.
  - `window_size` (int): Number of historical process samples to fetch (default: 24 samples).
- **Output:** `cpu_vec, ram_vec` (pd.DataFrame): Process feature vectors with peaks, gradients, and metadata.

---

### 3. `build_unified_vectors`

- **Description:** Combines `sys_vec`, `ram_vec`, and `cpu_vec` into the 24-column `ML_FEATURES` DataFrame consumed by `i_forest_predict.py` / `i_forest_train.py` alongside the structured `metadata_payload` consumed by `llm_layer.py` and `rule_diagnosis.py`.
- **Input:**
  - `sys_vec, ram_vec, cpu_vec` (pd.DataFrame): Engineered system and process vectors.
- **Output:**
  - `i_forest_features_df` (pd.DataFrame): 24-feature DataFrame passed into Isolation Forest training or inference.
  - `metadata_payload` (dict): Process and timestamp metadata (`cpu_1..3`, `ram_1..3`, peaks, gradients).

---

### 4. `get_inference_payload_predict` & `get_inference_payload_train`

- **Description:** Orchestrates session warm-up validation (`_has_warmed_up_session`), system/process extraction, and unified vector assembly for live inference (`get_inference_payload_predict`) and training collection (`get_inference_payload_train`).
- **Input:**
  - `db_path` (str): Path to the centralized SQLite database.
- **Output:**
  - `(i_forest_features_df, metadata_payload)` once warmed up, or `(None, None)` during cold start.

---

# `os_doctor_db.py` & `i_forest_train.py`

**Description:** Handles `sqlite3`-backed Linux baseline collection, multi-tier synthetic seeding (`seed_linux_baseline_tables`), and validated per-workload model training (`train_isolation_forest_model`, `train_all_workloads`) across `WORKLOADS[0..3]` (`idle`, `browsing`, `coding`, `gaming`).

## 1. `write_to_os_doctor_train()` & `train_isolation_forest_model()`
**Description:** Reads and writes workload-specific training tables (`os_doctor_train_idle`, `os_doctor_train_browsing`, `os_doctor_train_coding`, `os_doctor_train_gaming`) directly via `sqlite3`, validates non-null Linux `/proc` telemetry and row counts (`>= 256`), fits a `RobustScaler` and `IsolationForest` per workload, and persists portable `scaler_<workload>.json` and `iso_forest_<workload>.json` baselines alongside `manifest.json`.

**Workflow:**
- Connects to `os_doctor.db` via Python's built-in `sqlite3` module (no external ORM required).
- Validates all 24 `ML_FEATURES` and rejects NULL `/proc` columns or tables with fewer than 256 rows.
- Standardizes feature vectors using `RobustScaler` (median / IQR) and fits `IsolationForest(n_estimators=100, contamination=0.002, max_samples=256, max_features=1.0, random_state=42)`.
- Exports per-workload `scaler_<workload>.json` and `iso_forest_<workload>.json` artifacts into `os_doctor/models/`.

---

# `i_forest_predict.py`
**Description:** Implements the real-time workload-adaptive inference loop (`load_available_models`, `evaluate_anomaly_tick`, `flag_anomaly`). Continuously pulls engineered telemetry via `get_inference_payload_predict`, selects the active workload's `IsolationForest` and `RobustScaler`, combines `RollingIQRCalibrator` scores with deterministic kernel guardrails, and writes anomaly payloads to `alerts.db` via `alerts_db.write_to_alerts_table()`.

---

# `llm_layer.py` & `rule_diagnosis.py`
**Description:** `llm_layer.py` is the sole writer to the `diagnoses` table in `alerts.db` (`init_diagnoses_table`, `write_diagnosis`, `process_alert`, `run_llm_daemon`). For each undiagnosed alert, it correlates the top offending process with deviant kernel metrics and queries configured LLM providers (`Groq` -> `Gemini` -> local `Ollama`). When `call_llm` returns `None` (offline or unconfigured API keys), `llm_layer.py` automatically invokes `rule_diagnosis.diagnose()` against `load_all_baselines()` to populate `issue`, `cause`, `suggested_action`, and numeric `confidence` with deterministic Linux remediation steps compatible with `dashboard/data_provider.py`.