"""Parameterized Linux training-table collector and baseline seeder for OS Doctor (WORKLOADS[0..3])."""
import argparse
from datetime import datetime, timedelta, timezone
import json
import math
import os
import random
import sqlite3
import sys
import time

import pandas as pd

import config
from config import DB_PATH, OS_DOCTOR_DB_PATH, WORKLOADS
from os_doctor.featuring import (
    ML_FEATURES,
    PROC_ML_FEATURES,
    get_inference_payload_train,
)

HOST_RESERVOIR_TABLE = "os_doctor_host_reservoir"
CALIBRATOR_STATE_TABLE = "os_doctor_calibrator_state"
DEFAULT_RESERVOIR_CAP = int(getattr(config, "OS_DOCTOR_RESERVOIR_CAP", 1024))
_INIT_OS_DOCTOR_DB_PATH = OS_DOCTOR_DB_PATH


def resolve_os_doctor_db_path(os_doctor_db_path: str | None = None) -> str:
    """Resolve canonical OS Doctor calibration/training DB path (honoring config overrides)."""
    raw = os_doctor_db_path
    if not raw or raw == _INIT_OS_DOCTOR_DB_PATH:
        raw = getattr(config, "OS_DOCTOR_DB_PATH", OS_DOCTOR_DB_PATH)
    return raw if os.path.isabs(raw) else os.path.join(config.BASE_DIR, raw)


def _open_os_doctor_db(os_doctor_db_path: str = OS_DOCTOR_DB_PATH) -> sqlite3.Connection:
    resolved_path = resolve_os_doctor_db_path(os_doctor_db_path)
    parent = os.path.dirname(os.path.abspath(resolved_path))
    if parent:
        os.makedirs(parent, exist_ok=True)
    conn = sqlite3.connect(resolved_path, timeout=5.0)
    conn.execute("PRAGMA busy_timeout=5000")
    conn.execute("PRAGMA journal_mode=WAL")
    conn.execute("PRAGMA synchronous=NORMAL")
    return conn


def init_host_persistence_tables(
    conn_or_path: sqlite3.Connection | str = OS_DOCTOR_DB_PATH,
) -> None:
    """Create confirmed healthy host reservoir and calibrator quantile state tables in os_doctor.db."""
    owns_conn = isinstance(conn_or_path, str)
    conn = _open_os_doctor_db(conn_or_path) if owns_conn else conn_or_path
    try:
        feature_columns = ",\n            ".join(f"{name} REAL NOT NULL" for name in ML_FEATURES)
        conn.execute(
            f"""
            CREATE TABLE IF NOT EXISTS {HOST_RESERVOIR_TABLE} (
                id          INTEGER PRIMARY KEY AUTOINCREMENT,
                workload_id INTEGER NOT NULL,
                timestamp   TEXT NOT NULL,
                {feature_columns}
            )
            """
        )
        conn.execute(
            f"""
            CREATE INDEX IF NOT EXISTS idx_osd_host_reservoir_wl_id
            ON {HOST_RESERVOIR_TABLE} (workload_id, id DESC)
            """
        )
        conn.execute(
            f"""
            CREATE TABLE IF NOT EXISTS {CALIBRATOR_STATE_TABLE} (
                workload_id           INTEGER PRIMARY KEY,
                sample_count          INTEGER NOT NULL DEFAULT 0,
                window_json           TEXT NOT NULL,
                q25_json              TEXT NOT NULL,
                median_json           TEXT NOT NULL,
                q75_json              TEXT NOT NULL,
                iqr_json              TEXT NOT NULL,
                total_confirmed_ticks INTEGER NOT NULL DEFAULT 0,
                last_refit_epoch      REAL NOT NULL DEFAULT 0.0,
                last_refit_row_count  INTEGER NOT NULL DEFAULT 0,
                updated_at            TEXT NOT NULL
            )
            """
        )
        conn.commit()
    finally:
        if owns_conn:
            conn.close()


def _insert_reservoir_row_on_conn(
    conn: sqlite3.Connection,
    wid: int,
    raw_vector,
    *,
    timestamp: str | None = None,
    max_rows: int = DEFAULT_RESERVOIR_CAP,
) -> int:
    """Insert one validated reservoir row and prune oldest rows to `<= max_rows` on `conn`."""
    cap = max(1, min(int(max_rows), DEFAULT_RESERVOIR_CAP))
    vals = [float(v) for v in raw_vector]
    if len(vals) != len(ML_FEATURES) or not all(math.isfinite(v) for v in vals):
        raise ValueError(
            f"Reservoir row for workload {wid} must contain {len(ML_FEATURES)} finite floats."
        )
    ts_str = str(timestamp) if timestamp else datetime.now(timezone.utc).isoformat()
    col_list = ", ".join(["workload_id", "timestamp", *ML_FEATURES])
    placeholders = ", ".join("?" for _ in range(2 + len(ML_FEATURES)))
    conn.execute(
        f"INSERT INTO {HOST_RESERVOIR_TABLE} ({col_list}) VALUES ({placeholders})",
        [wid, ts_str, *vals],
    )
    conn.execute(
        f"""
        DELETE FROM {HOST_RESERVOIR_TABLE}
        WHERE workload_id = ?
          AND id NOT IN (
              SELECT id FROM {HOST_RESERVOIR_TABLE}
              WHERE workload_id = ?
              ORDER BY id DESC
              LIMIT ?
          )
        """,
        (wid, wid, cap),
    )
    return int(
        conn.execute(
            f"SELECT COUNT(*) FROM {HOST_RESERVOIR_TABLE} WHERE workload_id = ?",
            (wid,),
        ).fetchone()[0]
    )


def _upsert_calibrator_state_on_conn(
    conn: sqlite3.Connection,
    wid: int,
    *,
    window_rows: list[list[float]],
    q25: list[float],
    median: list[float],
    q75: list[float],
    iqr: list[float],
    total_confirmed_ticks: int,
    last_refit_epoch: float | None = None,
    last_refit_row_count: int | None = None,
) -> None:
    """Upsert RollingIQRCalibrator window and quantile state on an open `conn`."""
    now_iso = datetime.now(timezone.utc).isoformat()
    existing = conn.execute(
        f"SELECT last_refit_epoch, last_refit_row_count FROM {CALIBRATOR_STATE_TABLE} WHERE workload_id = ?",
        (wid,),
    ).fetchone()
    refit_ep = (
        float(last_refit_epoch)
        if last_refit_epoch is not None
        else (float(existing[0]) if existing else 0.0)
    )
    refit_rows = (
        int(last_refit_row_count)
        if last_refit_row_count is not None
        else (int(existing[1]) if existing else 0)
    )
    conn.execute(
        f"""
        INSERT INTO {CALIBRATOR_STATE_TABLE} (
            workload_id, sample_count, window_json, q25_json, median_json,
            q75_json, iqr_json, total_confirmed_ticks, last_refit_epoch,
            last_refit_row_count, updated_at
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        ON CONFLICT(workload_id) DO UPDATE SET
            sample_count = excluded.sample_count,
            window_json = excluded.window_json,
            q25_json = excluded.q25_json,
            median_json = excluded.median_json,
            q75_json = excluded.q75_json,
            iqr_json = excluded.iqr_json,
            total_confirmed_ticks = excluded.total_confirmed_ticks,
            last_refit_epoch = excluded.last_refit_epoch,
            last_refit_row_count = excluded.last_refit_row_count,
            updated_at = excluded.updated_at
        """,
        (
            wid,
            len(window_rows),
            json.dumps(window_rows, separators=(",", ":")),
            json.dumps([float(v) for v in q25], separators=(",", ":")),
            json.dumps([float(v) for v in median], separators=(",", ":")),
            json.dumps([float(v) for v in q75], separators=(",", ":")),
            json.dumps([float(v) for v in iqr], separators=(",", ":")),
            int(total_confirmed_ticks),
            refit_ep,
            refit_rows,
            now_iso,
        ),
    )


def append_host_reservoir_row(
    os_doctor_db_path: str,
    workload_id: int,
    raw_vector,
    *,
    timestamp: str | None = None,
    max_rows: int = DEFAULT_RESERVOIR_CAP,
) -> int:
    """
    Append one confirmed healthy 24-feature host tick to `os_doctor_host_reservoir`
    and enforce a strict per-workload cap (`<= max_rows`, <= 1024 by default).
    Returns the current row count for `workload_id`.
    """
    wid = resolve_workload_id(workload_id)
    conn = _open_os_doctor_db(os_doctor_db_path)
    try:
        init_host_persistence_tables(conn)
        row_count = _insert_reservoir_row_on_conn(
            conn,
            wid,
            raw_vector,
            timestamp=timestamp,
            max_rows=max_rows,
        )
        conn.commit()
        return row_count
    finally:
        conn.close()


def persist_host_tick_and_calibrator_state(
    os_doctor_db_path: str,
    workload_id: int,
    raw_vector,
    *,
    timestamp: str | None = None,
    max_rows: int = DEFAULT_RESERVOIR_CAP,
    window_rows: list[list[float]],
    q25: list[float],
    median: list[float],
    q75: list[float],
    iqr: list[float],
    total_confirmed_ticks: int,
    last_refit_epoch: float | None = None,
    last_refit_row_count: int | None = None,
) -> int:
    """Persist reservoir row and updated calibrator quantile state in a single WAL transaction."""
    wid = resolve_workload_id(workload_id)
    conn = _open_os_doctor_db(os_doctor_db_path)
    try:
        init_host_persistence_tables(conn)
        row_count = _insert_reservoir_row_on_conn(
            conn,
            wid,
            raw_vector,
            timestamp=timestamp,
            max_rows=max_rows,
        )
        _upsert_calibrator_state_on_conn(
            conn,
            wid,
            window_rows=window_rows,
            q25=q25,
            median=median,
            q75=q75,
            iqr=iqr,
            total_confirmed_ticks=total_confirmed_ticks,
            last_refit_epoch=last_refit_epoch,
            last_refit_row_count=last_refit_row_count,
        )
        conn.commit()
        return row_count
    finally:
        conn.close()


def get_host_reservoir_count(os_doctor_db_path: str, workload_id: int) -> int:
    """Return the number of persisted confirmed healthy reservoir rows for `workload_id`."""
    wid = resolve_workload_id(workload_id)
    if not os_doctor_db_path or not os.path.exists(os_doctor_db_path):
        return 0
    conn = _open_os_doctor_db(os_doctor_db_path)
    try:
        tbl = conn.execute(
            "SELECT 1 FROM sqlite_master WHERE type='table' AND name=?",
            (HOST_RESERVOIR_TABLE,),
        ).fetchone()
        if not tbl:
            return 0
        return int(
            conn.execute(
                f"SELECT COUNT(*) FROM {HOST_RESERVOIR_TABLE} WHERE workload_id = ?",
                (wid,),
            ).fetchone()[0]
        )
    finally:
        conn.close()


def load_host_reservoir_dataframe(
    os_doctor_db_path: str,
    workload_id: int,
    *,
    limit: int = DEFAULT_RESERVOIR_CAP,
) -> pd.DataFrame:
    """Load persisted confirmed healthy host feature rows for `workload_id` in ML_FEATURES order."""
    wid = resolve_workload_id(workload_id)
    if not os_doctor_db_path or not os.path.exists(os_doctor_db_path):
        return pd.DataFrame(columns=ML_FEATURES)
    conn = _open_os_doctor_db(os_doctor_db_path)
    try:
        tbl = conn.execute(
            "SELECT 1 FROM sqlite_master WHERE type='table' AND name=?",
            (HOST_RESERVOIR_TABLE,),
        ).fetchone()
        if not tbl:
            return pd.DataFrame(columns=ML_FEATURES)
        cols_sql = ", ".join(ML_FEATURES)
        rows = conn.execute(
            f"""
            SELECT {cols_sql}
            FROM (
                SELECT id, {cols_sql}
                FROM {HOST_RESERVOIR_TABLE}
                WHERE workload_id = ?
                ORDER BY id DESC
                LIMIT ?
            )
            ORDER BY id ASC
            """,
            (wid, max(1, int(limit))),
        ).fetchall()
        return pd.DataFrame(rows, columns=ML_FEATURES)
    finally:
        conn.close()


def save_calibrator_state(
    os_doctor_db_path: str,
    workload_id: int,
    *,
    window_rows: list[list[float]],
    q25: list[float],
    median: list[float],
    q75: list[float],
    iqr: list[float],
    total_confirmed_ticks: int,
    last_refit_epoch: float | None = None,
    last_refit_row_count: int | None = None,
) -> None:
    """Upsert RollingIQRCalibrator window and quantile state for `workload_id` in os_doctor.db."""
    wid = resolve_workload_id(workload_id)
    conn = _open_os_doctor_db(os_doctor_db_path)
    try:
        init_host_persistence_tables(conn)
        _upsert_calibrator_state_on_conn(
            conn,
            wid,
            window_rows=window_rows,
            q25=q25,
            median=median,
            q75=q75,
            iqr=iqr,
            total_confirmed_ticks=total_confirmed_ticks,
            last_refit_epoch=last_refit_epoch,
            last_refit_row_count=last_refit_row_count,
        )
        conn.commit()
    finally:
        conn.close()


def load_calibrator_state(os_doctor_db_path: str) -> dict[int, dict]:
    """Load persisted RollingIQRCalibrator state for all workloads from os_doctor.db."""
    if not os_doctor_db_path or not os.path.exists(os_doctor_db_path):
        return {}
    conn = _open_os_doctor_db(os_doctor_db_path)
    try:
        tbl = conn.execute(
            "SELECT 1 FROM sqlite_master WHERE type='table' AND name=?",
            (CALIBRATOR_STATE_TABLE,),
        ).fetchone()
        if not tbl:
            return {}
        rows = conn.execute(
            f"""
            SELECT workload_id, sample_count, window_json, q25_json, median_json,
                   q75_json, iqr_json, total_confirmed_ticks, last_refit_epoch,
                   last_refit_row_count, updated_at
            FROM {CALIBRATOR_STATE_TABLE}
            """
        ).fetchall()
        out: dict[int, dict] = {}
        for row in rows:
            wid = int(row[0])
            if wid not in WORKLOADS:
                continue
            try:
                out[wid] = {
                    "sample_count": int(row[1]),
                    "window": json.loads(row[2]),
                    "q25": json.loads(row[3]),
                    "median": json.loads(row[4]),
                    "q75": json.loads(row[5]),
                    "iqr": json.loads(row[6]),
                    "total_confirmed_ticks": int(row[7]),
                    "last_refit_epoch": float(row[8]),
                    "last_refit_row_count": int(row[9]),
                    "updated_at": str(row[10]),
                }
            except (TypeError, ValueError, json.JSONDecodeError):
                continue
        return out
    finally:
        conn.close()


def update_refit_metadata(
    os_doctor_db_path: str,
    workload_id: int,
    *,
    last_refit_epoch: float,
    last_refit_row_count: int,
) -> None:
    """Persist updated background refit timestamp and confirmed-tick watermark for `workload_id`."""
    wid = resolve_workload_id(workload_id)
    now_iso = datetime.now(timezone.utc).isoformat()
    conn = _open_os_doctor_db(os_doctor_db_path)
    try:
        init_host_persistence_tables(conn)
        cur = conn.execute(
            f"""
            UPDATE {CALIBRATOR_STATE_TABLE}
            SET last_refit_epoch = ?, last_refit_row_count = ?, updated_at = ?
            WHERE workload_id = ?
            """,
            (float(last_refit_epoch), int(last_refit_row_count), now_iso, wid),
        )
        if cur.rowcount == 0:
            conn.execute(
                f"""
                INSERT INTO {CALIBRATOR_STATE_TABLE} (
                    workload_id, sample_count, window_json, q25_json, median_json,
                    q75_json, iqr_json, total_confirmed_ticks, last_refit_epoch,
                    last_refit_row_count, updated_at
                ) VALUES (?, 0, '[]', '[]', '[]', '[]', '[]', ?, ?, ?, ?)
                """,
                (wid, int(last_refit_row_count), float(last_refit_epoch), int(last_refit_row_count), now_iso),
            )
        conn.commit()
    finally:
        conn.close()


def resolve_workload_id(workload) -> int:
    """
    Normalize a workload identifier (0..3 integer or workload name string)
    into a valid WORKLOADS integer key.
    """
    if isinstance(workload, bool):
        raise ValueError(f"Invalid workload {workload!r}. Expected 0-3 or workload name.")
    if isinstance(workload, int):
        if workload in WORKLOADS:
            return workload
        raise ValueError(f"Unknown workload_id {workload}. Must be one of {sorted(WORKLOADS)}.")
    if isinstance(workload, str):
        stripped = workload.strip().lower()
        if stripped.isdigit() and int(stripped) in WORKLOADS:
            return int(stripped)
        for wid, cfg in WORKLOADS.items():
            if cfg["name"].lower() == stripped:
                return wid
    valid_names = ", ".join(f"{wid}={cfg['name']}" for wid, cfg in sorted(WORKLOADS.items()))
    raise ValueError(f"Unknown workload {workload!r}. Valid workloads: {valid_names}")


def _ensure_linux_platform() -> None:
    if sys.platform != "linux":
        raise RuntimeError(
            f"OS Doctor training collection requires Linux (/proc telemetry), got platform '{sys.platform}'."
        )


def create_connection(os_doctor_db_path: str = OS_DOCTOR_DB_PATH, workload_id: int = 0) -> sqlite3.Connection:
    """Create or open the SQLite connection and initialize the target workload training table."""
    wid = resolve_workload_id(workload_id)
    table_name = WORKLOADS[wid]["table"]

    conn = _open_os_doctor_db(os_doctor_db_path)
    cursor = conn.cursor()

    feature_columns = ",\n            ".join(f"{name} REAL" for name in ML_FEATURES)
    query = f"""CREATE TABLE IF NOT EXISTS {table_name} (
            id          INTEGER PRIMARY KEY AUTOINCREMENT,
            timestamp   TEXT NOT NULL,
            {feature_columns}
            )
        """
    cursor.execute(query)
    conn.commit()
    return conn


def write_to_os_doctor_train(
    ml_features_df: pd.DataFrame,
    timestamp,
    os_doctor_db_path: str = OS_DOCTOR_DB_PATH,
    workload_id: int = 0,
) -> int:
    """
    Append validated Linux feature rows into WORKLOADS[workload_id]['table'].
    Raises RuntimeError on non-Linux platforms and ValueError if /proc columns are NULL.
    """
    _ensure_linux_platform()
    wid = resolve_workload_id(workload_id)
    workload = WORKLOADS[wid]
    table_name = workload["table"]

    df_to_write = ml_features_df[ML_FEATURES].apply(pd.to_numeric, errors="coerce").copy()
    null_proc = [col for col in PROC_ML_FEATURES if df_to_write[col].isna().any()]
    if null_proc:
        raise ValueError(
            f"Cannot write training rows for workload '{workload['name']}': "
            f"NULL /proc column(s): {', '.join(null_proc)}"
        )

    df_to_write.insert(0, "timestamp", timestamp)

    conn = create_connection(os_doctor_db_path, wid)
    try:
        df_to_write.to_sql(
            name=table_name,
            con=conn,
            if_exists="append",
            index=False,
        )
        conn.commit()
    finally:
        conn.close()

    return len(df_to_write)


def execute_os_doctor_db(
    workload_id: int,
    db_path: str = DB_PATH,
    os_doctor_db_path: str = OS_DOCTOR_DB_PATH,
    poll_interval: float = 5.0,
    max_rows: int | None = None,
) -> int:
    """
    Continuously collect engineered Linux telemetry vectors into the workload's
    training table in os_doctor.db.
    """
    _ensure_linux_platform()
    wid = resolve_workload_id(workload_id)
    workload = WORKLOADS[wid]
    table_name = workload["table"]
    name = workload["name"]

    conn = create_connection(os_doctor_db_path, wid)
    row = conn.execute(f"SELECT timestamp FROM {table_name} ORDER BY id DESC LIMIT 1").fetchone()
    last_written_timestamp = row[0] if row else None
    appended = 0

    try:
        print(f"Starting the appending process for {table_name} ({name}). Press Ctrl+C to stop")
        while True:
            try:
                ml_features_df, metadata = get_inference_payload_train(db_path, coerce_nulls=False)
                if ml_features_df is not None and metadata is not None:
                    timestamp = metadata["timestamp"]
                    if timestamp == last_written_timestamp:
                        print(f"[{name}] No new telemetry since the last row. Skipping.")
                    else:
                        appended += write_to_os_doctor_train(
                            ml_features_df,
                            timestamp,
                            os_doctor_db_path=os_doctor_db_path,
                            workload_id=wid,
                        )
                        last_written_timestamp = timestamp
                        print(f"[{name}] Successfully appended to {table_name} (session rows: {appended})")
                        if max_rows is not None and appended >= max_rows:
                            break
            except Exception as exc:
                print(f"[{name}] Collection error: {exc}")

            if max_rows is not None and appended >= max_rows:
                break
            time.sleep(poll_interval)
    except KeyboardInterrupt:
        print("\nAppending process stopped.")
    finally:
        conn.close()

    return appended


def _sample_clamped_gauss(rng: random.Random, mu: float, sigma: float, low: float, high: float) -> float:
    return round(max(low, min(high, rng.gauss(mu, sigma))), 4)


def generate_linux_workload_dataframe(
    workload_id: int,
    n_rows: int = 512,
    seed: int = 42,
) -> tuple[pd.DataFrame, list[str]]:
    """
    Synthesize realistic multi-tier (8 GB / 16 GB / 64 GB) healthy Linux kernel
    and PSI telemetry across all 24 ML_FEATURES for WORKLOADS[0..3].

    Anchored on Linux (/proc/stat, /proc/vmstat, /proc/sys/fs/file-nr, /proc/net/snmp)
    and calibrated so every continuous Linux feature exhibits realistic variance while
    zero-at-rest fault counters remain 0.0 during healthy operation.
    """
    _ensure_linux_platform()
    wid = resolve_workload_id(workload_id)
    if n_rows < 256:
        raise ValueError(f"n_rows must be >= 256 for Linux baseline generation, got {n_rows}.")

    # Verify core Linux /proc files are readable on this host before generating baselines.
    for proc_path in ("/proc/stat", "/proc/vmstat", "/proc/sys/fs/file-nr", "/proc/net/snmp"):
        with open(proc_path, "r", encoding="utf-8") as fh:
            if not fh.readline():
                raise RuntimeError(f"Linux procfs source '{proc_path}' returned empty output.")

    rng = random.Random(seed + wid * 1009)
    start_ts = datetime(2026, 11, 1, 12, 0, 0, tzinfo=timezone.utc)

    # Workload-specific envelopes across 3 hardware tiers (64 GB workstation, 16 GB desktop, 8 GB laptop)
    profiles = {
        0: {  # idle (including post-coding cooldown transitions)
            "cpu_tiers": ((1.8, 0.9), (3.4, 1.4), (5.2, 1.8)),
            "cpu_bounds": (0.2, 11.5),
            "cpu_grad_sigma": 1.6,
            "mem_tiers": ((20.0, 4.0), (38.0, 6.0), (56.0, 6.5)),
            "mem_bounds": (10.0, 74.0),
            "mem_grad_sigma": 0.12,
            "nr_run": (0.12, 0.07, 0.01, 0.42),
            "ctx_sw": (42.0, 22.0, 4.0, 150.0),
            "iowait": (0.14, 0.12, 0.0, 0.95),
            "cpu_psi": (0.06, 0.06, 0.0, 0.45),
            "pgmaj": (0.08, 0.09, 0.0, 0.70),
            "d_read": (0.05, 0.07, 0.0, 0.55),
            "d_write": (0.06, 0.08, 0.0, 0.65),
            "io_lat": (0.35, 0.28, 0.01, 1.80),
            "io_psi": (0.05, 0.05, 0.0, 0.40),
            "fd_grad_sigma": 0.85,
            "thr_grad_sigma": 1.4,
            "freq_dev_sigma": 75.0,
            "retrans": (0.02, 0.03, 0.0, 0.20),
        },
        1: {  # browsing
            "cpu_tiers": ((9.5, 3.5), (17.5, 5.5), (26.0, 6.5)),
            "cpu_bounds": (2.5, 46.0),
            "cpu_grad_sigma": 3.4,
            "mem_tiers": ((26.0, 5.0), (49.0, 7.5), (68.0, 7.0)),
            "mem_bounds": (14.0, 84.0),
            "mem_grad_sigma": 0.42,
            "nr_run": (0.36, 0.16, 0.05, 1.05),
            "ctx_sw": (260.0, 130.0, 40.0, 850.0),
            "iowait": (0.42, 0.30, 0.0, 2.20),
            "cpu_psi": (0.45, 0.35, 0.0, 2.40),
            "pgmaj": (0.45, 0.38, 0.0, 2.80),
            "d_read": (0.65, 0.60, 0.0, 4.20),
            "d_write": (0.55, 0.48, 0.0, 3.40),
            "io_lat": (0.95, 0.65, 0.02, 4.20),
            "io_psi": (0.32, 0.28, 0.0, 1.90),
            "fd_grad_sigma": 3.2,
            "thr_grad_sigma": 4.5,
            "freq_dev_sigma": 130.0,
            "retrans": (0.10, 0.11, 0.0, 0.75),
        },
        2: {  # coding (and active compilation bursts)
            "cpu_tiers": ((15.0, 5.5), (29.0, 9.0), (46.0, 11.0)),
            "cpu_bounds": (4.0, 78.0),
            "cpu_grad_sigma": 5.2,
            "mem_tiers": ((28.0, 5.5), (52.0, 8.0), (70.0, 7.0)),
            "mem_bounds": (16.0, 85.0),
            "mem_grad_sigma": 0.55,
            "nr_run": (0.68, 0.34, 0.08, 2.10),
            "ctx_sw": (680.0, 360.0, 90.0, 2400.0),
            "iowait": (0.85, 0.62, 0.0, 4.20),
            "cpu_psi": (1.15, 0.90, 0.0, 5.50),
            "pgmaj": (0.65, 0.55, 0.0, 3.80),
            "d_read": (1.60, 1.35, 0.0, 9.00),
            "d_write": (1.45, 1.20, 0.0, 7.50),
            "io_lat": (1.35, 0.95, 0.03, 5.80),
            "io_psi": (0.65, 0.55, 0.0, 3.80),
            "fd_grad_sigma": 4.6,
            "thr_grad_sigma": 6.2,
            "freq_dev_sigma": 165.0,
            "retrans": (0.07, 0.08, 0.0, 0.55),
        },
        3: {  # gaming (sustained rendering & physics across 4-core to 16-core hosts)
            "cpu_tiers": ((46.0, 7.5), (63.0, 8.5), (75.0, 7.0)),
            "cpu_bounds": (28.0, 89.0),
            "cpu_grad_sigma": 4.0,
            "mem_tiers": ((26.0, 5.5), (58.0, 8.0), (76.0, 5.5)),
            "mem_bounds": (16.0, 88.0),
            "mem_grad_sigma": 0.35,
            "nr_run": (1.18, 0.42, 0.25, 2.60),
            "ctx_sw": (1750.0, 680.0, 350.0, 4200.0),
            "iowait": (0.58, 0.42, 0.0, 2.80),
            "cpu_psi": (2.20, 1.35, 0.05, 7.50),
            "pgmaj": (0.52, 0.45, 0.0, 3.20),
            "d_read": (2.40, 1.90, 0.0, 12.50),
            "d_write": (0.85, 0.70, 0.0, 4.50),
            "io_lat": (1.10, 0.75, 0.03, 4.80),
            "io_psi": (0.48, 0.38, 0.0, 2.60),
            "fd_grad_sigma": 2.4,
            "thr_grad_sigma": 3.8,
            "freq_dev_sigma": 140.0,
            "retrans": (0.09, 0.10, 0.0, 0.65),
        },
    }

    p = profiles[wid]
    rows = []
    timestamps = []

    for i in range(n_rows):
        tier = i % 3
        tier_shift = float(tier - 1)  # -1.0 (64 GB / 16-core), 0.0 (16 GB), +1.0 (8 GB / 4-core)
        cpu_mu, cpu_sd = p["cpu_tiers"][tier]
        mem_mu, mem_sd = p["mem_tiers"][tier]

        # Latent workload burst factors so pure cold-start baselines accurately capture
        # coupled CPU+scheduler demand and coupled NVMe throughput+latency+iowait bursts.
        # Clamp latent factors gently so synthetic healthy cold-start rows avoid spurious
        # extreme multi-dimensional joint outliers.
        z_limit = 1.65 if wid == 0 else 1.85
        z_cpu = max(-z_limit, min(z_limit, rng.gauss(0.0, 1.0)))
        z_io_indep = max(-z_limit, min(z_limit, rng.gauss(0.0, 1.0)))
        cpu_io_coupling = 0.45 if wid in (2, 3) else (0.30 if wid == 1 else 0.12)
        z_io = cpu_io_coupling * z_cpu + math.sqrt(max(0.0, 1.0 - cpu_io_coupling ** 2)) * z_io_indep

        # Mild coupling for idle (where background ticks are mostly uncorrelated) and
        # strong realistic coupling for active workloads (browsing/coding/gaming).
        cpu_w = 0.30 if wid == 0 else 0.62
        io_w = 0.25 if wid == 0 else 0.62
        tier_k = 0.0 if wid == 0 else 0.22

        def _coupled(
            mu: float,
            sd: float,
            low: float,
            high: float,
            latent: float,
            weight: float,
            tier_scale: float = 0.0,
        ) -> float:
            # Variance of tier_shift over {-1, 0, +1} is 2/3; preserve unit total variance.
            rem_var = max(0.0, 1.0 - weight * weight - (2.0 / 3.0) * tier_scale * tier_scale)
            indep = math.sqrt(rem_var)
            z_total = tier_scale * tier_shift + weight * latent + indep * rng.gauss(0.0, 1.0)
            val = mu + sd * z_total
            return round(max(low, min(high, val)), 4)

        timestamps.append((start_ts + timedelta(seconds=5 * i)).isoformat())
        rows.append({
            "nr_running_per_core": _coupled(*p["nr_run"], z_cpu, cpu_w, tier_k),
            "involuntary_context_switch_rate": _coupled(*p["ctx_sw"], z_cpu, cpu_w * 0.9, tier_k),
            "uninterruptible_d_state_count": 0.0,
            "cpu_usage_percent": _coupled(cpu_mu, cpu_sd, *p["cpu_bounds"], z_cpu, min(0.85, cpu_w + 0.12)),
            "cpu_usage_percent_gradient": round(rng.gauss(0.0, p["cpu_grad_sigma"]), 4),
            "cpu_iowait_time": _coupled(*p["iowait"], z_io, io_w * 0.9),
            "cpu_psi_some_avg10": _coupled(*p["cpu_psi"], z_cpu, cpu_w * 0.85, tier_k * 0.6),
            "memory_percent": _sample_clamped_gauss(rng, mem_mu, mem_sd, *p["mem_bounds"]),
            "memory_percent_gradient": round(rng.gauss(0.0, p["mem_grad_sigma"]), 4),
            "memory_psi_full_avg10": 0.0,
            "direct_reclaim_rate": 0.0,
            "major_page_fault_rate": _coupled(*p["pgmaj"], z_io, io_w * 0.6),
            "swap_out_rate": 0.0,
            "disk_read_mb_s": _coupled(*p["d_read"], z_io, io_w),
            "disk_write_mb_s": _coupled(*p["d_write"], z_io, io_w * 0.95),
            "io_latency": _coupled(*p["io_lat"], z_io, io_w),
            "io_psi_some_avg10": _coupled(*p["io_psi"], z_io, io_w * 0.95),
            "io_psi_full_avg10": 0.0,
            "open_fds_gradient": round(rng.gauss(0.0, p["fd_grad_sigma"]), 4),
            "thread_count_gradient": round(rng.gauss(0.0, p["thr_grad_sigma"]), 4),
            "zombie_process_count": 0.0,
            "cpu_frequency_deviation": round(rng.gauss(0.0, p["freq_dev_sigma"]), 4),
            "thermal_throttling_events": 0.0,
            "tcp_retrans_rate": _sample_clamped_gauss(rng, *p["retrans"]),
        })

    return pd.DataFrame(rows, columns=ML_FEATURES), timestamps


def seed_linux_baseline_tables(
    os_doctor_db_path: str = OS_DOCTOR_DB_PATH,
    rows_per_workload: int = 512,
    seed: int = 42,
    replace_existing: bool = True,
) -> dict[int, int]:
    """Populate WORKLOADS[0..3] training tables in os_doctor.db with validated Linux baselines."""
    _ensure_linux_platform()
    counts: dict[int, int] = {}

    for wid in sorted(WORKLOADS):
        table_name = WORKLOADS[wid]["table"]
        if replace_existing:
            conn = sqlite3.connect(os_doctor_db_path)
            conn.execute(f"DROP TABLE IF EXISTS {table_name}")
            conn.commit()
            conn.close()

        df, timestamps = generate_linux_workload_dataframe(wid, n_rows=rows_per_workload, seed=seed)
        counts[wid] = write_to_os_doctor_train(
            df,
            timestamps,
            os_doctor_db_path=os_doctor_db_path,
            workload_id=wid,
        )

    return counts


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Parameterized Linux training-table collector for OS Doctor (WORKLOADS[0..3])."
    )
    parser.add_argument(
        "--workload",
        default="idle",
        help="Target workload ID (0..3) or name (idle, browsing, coding, gaming).",
    )
    parser.add_argument(
        "--interval",
        type=float,
        default=5.0,
        help="Polling interval in seconds (default: 5.0).",
    )
    parser.add_argument(
        "--max-rows",
        type=int,
        default=None,
        help="Optional cap on rows collected before exiting.",
    )
    parser.add_argument(
        "--seed-baselines",
        action="store_true",
        help="Populate all 4 Linux baseline training tables with multi-tier Linux telemetry.",
    )
    parser.add_argument(
        "--rows-per-workload",
        type=int,
        default=512,
        help="Row count per workload when --seed-baselines is set (default: 512, minimum: 256).",
    )
    args = parser.parse_args()

    if args.seed_baselines:
        written = seed_linux_baseline_tables(rows_per_workload=args.rows_per_workload)
        for wid, count in written.items():
            print(f"[{WORKLOADS[wid]['name']}] Seeded {count} Linux rows into {WORKLOADS[wid]['table']}.")
    else:
        execute_os_doctor_db(
            workload_id=resolve_workload_id(args.workload),
            poll_interval=args.interval,
            max_rows=args.max_rows,
        )
