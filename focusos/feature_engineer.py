"""
FocusOS Statistical Feature Engineering Module
Computes 22-feature statistical vector from live sliding telemetry window
for 7-class XGBoost Workload Classifier inference, accelerated via Rust PyO3
(`focusos_kernel`) with an exact pure-Python fallback (`extract_features_py`).
"""

from __future__ import annotations

from datetime import datetime
import json
import math
import os
import re
import sys

import numpy as np
import pandas as pd

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config import DB_PATH, SLIDING_WIND_N
from focusos.kernel import get_rust_kernel
from focusos.sliding_window import get_cached_read_connection, get_window_from_db

# Canonical 22-Feature Schema aligned with live layer1_sys units and 7-class dataset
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

_VSCODE_TOKENS = (
    "code",
    "code-insiders",
    "vsls-agent",
    "antigravity",
    "antigravity-ide",
    "sublime",
    "sublime_text",
    "pycharm",
    "cursor",
    "idea",
    "nvim",
    "vim",
)
_BROWSER_TOKENS = (
    "chrome",
    "chromium",
    "google-chrome",
    "google-chrome-stable",
    "firefox",
    "brave",
    "msedge",
    "opera",
    "vivaldi",
)
_COMPILER_TOKENS = (
    "gcc",
    "cc1",
    "cc1plus",
    "g++",
    "clang",
    "clang++",
    "rustc",
    "javac",
    "make",
    "ninja",
    "cargo",
    "ld",
    "as",
    "collect2",
    "cmake",
)
_INFRA_EXCLUDE = (
    "python",
    "python3",
    "cognios",
    "streamlit",
    "cognios_as_daemon",
)


def _compile_delimited_regex(tokens: tuple[str, ...]) -> re.Pattern:
    escaped = "|".join(re.escape(t) for t in tokens)
    return re.compile(rf"(?:^|[^a-z0-9])(?:{escaped})(?:[^a-z0-9]|$)")


_VSCODE_RE = _compile_delimited_regex(_VSCODE_TOKENS)
_BROWSER_RE = _compile_delimited_regex(_BROWSER_TOKENS)
_COMPILER_RE = _compile_delimited_regex(_COMPILER_TOKENS)


def _parse_ts_seconds(val) -> float | None:
    if val is None:
        return None
    if isinstance(val, (int, float)):
        f = float(val)
        return f if math.isfinite(f) else None
    s = str(val).strip()
    if not s:
        return None
    try:
        return datetime.fromisoformat(s).timestamp()
    except ValueError:
        try:
            f = float(s)
            return f if math.isfinite(f) else None
        except ValueError:
            return None


_FEATURE_INDEX = pd.Index(FEATURE_COLUMNS)

_FAST_DB_SQL = """
SELECT
    timestamp,
    process_data,
    cpu_usage_percent,
    memory_percent,
    swap_percent,
    net_bytes_sent,
    net_bytes_recv,
    net_rate_mb_s,
    udp_tcp_ratio,
    disk_read_mb_s,
    disk_write_mb_s,
    total_processes,
    num_threads,
    load_avg_1,
    cpu_ctx_switches,
    cpu_user_time,
    cpu_system_time,
    cpu_psi_some_avg10,
    COALESCE(memory_psi_some_avg10, memory_psi_full_avg10),
    io_psi_some_avg10
FROM layer1_sys
ORDER BY timestamp DESC
LIMIT ?
"""


def _compute_window_dt_fast(df: pd.DataFrame, col_map: dict[str, int], n: int) -> float:
    if n <= 1:
        return 1.0
    idx = col_map.get("timestamp")
    if idx is not None:
        ts_arr = df._get_column_array(idx)
        t0 = _parse_ts_seconds(ts_arr[0])
        t1 = _parse_ts_seconds(ts_arr[n - 1])
        if t0 is not None and t1 is not None:
            return max(1.0, float(t1 - t0))
    return float(n)


def _col_to_float_list_fast(df: pd.DataFrame, col_map: dict[str, int], n: int, *candidates: str) -> list[float]:
    for col in candidates:
        idx = col_map.get(col)
        if idx is None:
            continue
        arr = df._get_column_array(idx)
        dtype_kind = getattr(arr.dtype, "kind", "")
        if dtype_kind == "f":
            vals = arr.tolist()
        elif dtype_kind in ("i", "u", "b"):
            vals = arr.astype(np.float64, copy=False).tolist()
        else:
            vals = (
                pd.to_numeric(df.iloc[:, idx], errors="coerce")
                .to_numpy(dtype=np.float64, na_value=np.nan)
                .tolist()
            )
        if any(math.isfinite(v) for v in vals):
            return vals
    return [float("nan")] * n


def _col_to_str_list_fast(df: pd.DataFrame, col_map: dict[str, int], col: str) -> list[str]:
    idx = col_map.get(col)
    if idx is None:
        return []
    raw_vals = df._get_column_array(idx).tolist()
    return [
        ""
        if (v is None or (isinstance(v, float) and math.isnan(v)))
        else (v if isinstance(v, str) else str(v))
        for v in raw_vals
    ]


def _finite_vals(vals: list[float]) -> list[float]:
    return [v for v in vals if math.isfinite(v)]


def _finite_mean(vals: list[float], default: float) -> float:
    fv = _finite_vals(vals)
    return (sum(fv) / len(fv)) if fv else default


def _finite_max(vals: list[float], default: float) -> float:
    fv = _finite_vals(vals)
    return max(fv) if fv else default


def _finite_pop_var(vals: list[float], default_single: float = 0.0) -> float:
    fv = _finite_vals(vals)
    if len(fv) <= 1:
        return default_single
    m = sum(fv) / len(fv)
    return sum((v - m) ** 2 for v in fv) / len(fv)


def _scan_process_flags_py(process_strings: list[str]) -> tuple[float, float, float]:
    vscode_active = False
    browser_active = False
    compiler_active = False

    for raw in process_strings:
        trimmed = raw.strip()
        if not trimmed:
            continue
        parsed = None
        if trimmed.startswith("["):
            try:
                obj = json.loads(trimmed)
                if isinstance(obj, list):
                    parsed = obj
            except (json.JSONDecodeError, ValueError, TypeError):
                parsed = None

        if parsed is not None:
            for item in parsed:
                if isinstance(item, (list, tuple)) and len(item) >= 1:
                    name_str = str(item[0]) if isinstance(item[0], str) else ""
                    try:
                        cpu_val = float(item[1]) if len(item) > 1 and item[1] is not None else 0.0
                    except (ValueError, TypeError):
                        cpu_val = 0.0
                elif isinstance(item, dict):
                    name_str = str(item.get("name") or "")
                    try:
                        cpu_val = float(item.get("cpu_percent") or item.get("cpu") or 0.0)
                    except (ValueError, TypeError):
                        cpu_val = 0.0
                else:
                    continue

                if not name_str:
                    continue
                name_lower = os.path.basename(name_str.strip().lower())
                if not name_lower:
                    continue

                if not vscode_active and _VSCODE_RE.search(name_lower):
                    vscode_active = True
                if not browser_active and _BROWSER_RE.search(name_lower):
                    browser_active = True
                if not compiler_active and not any(ex in name_lower for ex in _INFRA_EXCLUDE):
                    if _COMPILER_RE.search(name_lower) or ("code" in name_lower and cpu_val > 50.0):
                        compiler_active = True

                if vscode_active and browser_active and compiler_active:
                    return 1.0, 1.0, 1.0
        else:
            lower = trimmed.lower()
            if not vscode_active and _VSCODE_RE.search(lower):
                vscode_active = True
            if not browser_active and _BROWSER_RE.search(lower):
                browser_active = True
            if not compiler_active and not any(ex in lower for ex in _INFRA_EXCLUDE):
                if _COMPILER_RE.search(lower):
                    compiler_active = True

    return (
        1.0 if vscode_active else 0.0,
        1.0 if browser_active else 0.0,
        1.0 if compiler_active else 0.0,
    )


def _extract_feature_vector_py(
    dt: float,
    cpu_cores: int,
    cpu_usage: list[float],
    memory_percent: list[float],
    swap_percent: list[float],
    net_bytes_sent: list[float],
    net_bytes_recv: list[float],
    net_rate_mb_s: list[float],
    udp_tcp_ratio: list[float],
    disk_read_mb_s: list[float],
    disk_write_mb_s: list[float],
    total_processes: list[float],
    num_threads: list[float],
    load_avg_1: list[float],
    cpu_ctx_switches: list[float],
    cpu_user_time: list[float],
    cpu_system_time: list[float],
    psi_cpu_some: list[float],
    psi_mem_some: list[float],
    psi_io_some: list[float],
    process_data: list[str],
) -> list[float]:
    cores = float(max(1, int(cpu_cores)))
    safe_dt = max(1.0, float(dt))

    cpu_mean = _finite_mean(cpu_usage, 0.0)
    cpu_max = _finite_max(cpu_usage, 0.0)
    cpu_variance = _finite_pop_var(cpu_usage, 0.0)

    ram_mean = _finite_mean(memory_percent, 0.0)
    mem_fv = _finite_vals(memory_percent)
    ram_growth_rate = (mem_fv[-1] - mem_fv[0]) if len(mem_fv) >= 1 else 0.0

    swap_mean = _finite_mean(swap_percent, 0.0)

    sent_fv = _finite_vals(net_bytes_sent)
    recv_fv = _finite_vals(net_bytes_recv)
    if len(sent_fv) >= 2 and len(recv_fv) >= 2:
        sent_delta = max(0.0, sent_fv[-1] - sent_fv[0])
        recv_delta = max(0.0, recv_fv[-1] - recv_fv[0])
        sent_rate_mb = sent_delta / (1048576.0 * safe_dt)
        recv_rate_mb = recv_delta / (1048576.0 * safe_dt)
        net_mean = sent_rate_mb + recv_rate_mb
        if net_mean > 0.02 and sent_rate_mb > 0.005 and recv_rate_mb > 0.005:
            net_symmetry = min(sent_rate_mb, recv_rate_mb) / (max(sent_rate_mb, recv_rate_mb) + 1e-5)
        else:
            net_symmetry = 0.03
    else:
        net_mean = _finite_mean(net_rate_mb_s, 0.0)
        net_symmetry = 0.03

    net_variance = _finite_pop_var(net_rate_mb_s, 0.0)
    udp_tcp = _finite_mean(udp_tcp_ratio, 0.10)

    disk_sums = [
        r + w
        for r, w in zip(disk_read_mb_s, disk_write_mb_s)
        if math.isfinite(r) and math.isfinite(w)
    ]
    disk_io_mean = (sum(disk_sums) / len(disk_sums)) if disk_sums else 0.0

    process_count_mean = _finite_mean(total_processes, 400.0)
    thread_count_mean = _finite_mean(num_threads, process_count_mean * 2.5)

    load_fv = _finite_vals(load_avg_1)
    load_avg = ((sum(load_fv) / len(load_fv)) / cores) if load_fv else (cpu_mean / 100.0)

    ctx_fv = _finite_vals(cpu_ctx_switches)
    ctx_switches = (max(0.0, ctx_fv[-1] - ctx_fv[0]) / (safe_dt * cores)) if len(ctx_fv) >= 2 else 65.0

    u_fv = _finite_vals(cpu_user_time)
    s_fv = _finite_vals(cpu_system_time)
    if len(u_fv) >= 2 and len(s_fv) >= 2:
        u_delta = max(0.0, u_fv[-1] - u_fv[0])
        s_delta = max(0.0, s_fv[-1] - s_fv[0])
        cpu_user_system_ratio = (u_delta / (s_delta + 1e-5)) if (u_delta > 0.0 or s_delta > 0.0) else 10.0
    else:
        cpu_user_system_ratio = 10.0

    psi_cpu = _finite_mean(psi_cpu_some, 0.0)
    psi_mem = _finite_mean(psi_mem_some, 0.0)
    psi_io = _finite_mean(psi_io_some, 0.0)

    vscode_active, browser_active, compiler_active = _scan_process_flags_py(process_data)

    return [
        float(cpu_mean),
        float(cpu_max),
        float(cpu_variance),
        float(ram_mean),
        float(ram_growth_rate),
        float(swap_mean),
        float(net_mean),
        float(net_symmetry),
        float(net_variance),
        float(udp_tcp),
        float(disk_io_mean),
        float(process_count_mean),
        float(thread_count_mean),
        float(load_avg),
        float(ctx_switches),
        float(cpu_user_system_ratio),
        float(psi_cpu),
        float(psi_mem),
        float(psi_io),
        float(vscode_active),
        float(browser_active),
        float(compiler_active),
    ]


def _prepare_window_columns(df: pd.DataFrame, cpu_cores: int | None = None):
    cores = max(1, int(cpu_cores or os.cpu_count() or 4))
    n = len(df)
    col_map = {name: idx for idx, name in enumerate(df.columns)}
    dt = _compute_window_dt_fast(df, col_map, n)
    return (
        dt,
        cores,
        _col_to_float_list_fast(df, col_map, n, "cpu_usage_percent"),
        _col_to_float_list_fast(df, col_map, n, "memory_percent"),
        _col_to_float_list_fast(df, col_map, n, "swap_percent"),
        _col_to_float_list_fast(df, col_map, n, "net_bytes_sent"),
        _col_to_float_list_fast(df, col_map, n, "net_bytes_recv", "net_bytes_received"),
        _col_to_float_list_fast(df, col_map, n, "net_rate_mb_s"),
        _col_to_float_list_fast(df, col_map, n, "udp_tcp_ratio"),
        _col_to_float_list_fast(df, col_map, n, "disk_read_mb_s", "disk_read"),
        _col_to_float_list_fast(df, col_map, n, "disk_write_mb_s", "disk_write"),
        _col_to_float_list_fast(df, col_map, n, "total_processes"),
        _col_to_float_list_fast(df, col_map, n, "num_threads"),
        _col_to_float_list_fast(df, col_map, n, "load_avg_1", "load_avg1"),
        _col_to_float_list_fast(df, col_map, n, "cpu_ctx_switches"),
        _col_to_float_list_fast(df, col_map, n, "cpu_user_time"),
        _col_to_float_list_fast(df, col_map, n, "cpu_system_time"),
        _col_to_float_list_fast(df, col_map, n, "cpu_psi_some_avg10", "psi_metrics_cpu"),
        _col_to_float_list_fast(df, col_map, n, "memory_psi_some_avg10", "memory_psi_full_avg10", "psi_metrics_mem"),
        _col_to_float_list_fast(df, col_map, n, "io_psi_some_avg10", "psi_metrics_io"),
        _col_to_str_list_fast(df, col_map, "process_data"),
    )


def _values_to_dataframe(values: list[float]) -> pd.DataFrame:
    return pd.DataFrame(
        np.asarray([values], dtype=np.float64),
        columns=_FEATURE_INDEX,
        copy=False,
    )


def extract_features_py(df: pd.DataFrame, cpu_cores: int | None = None) -> pd.DataFrame | None:
    """Pure-Python reference implementation of 22-feature sliding-window extraction."""
    try:
        if df is None or df.empty:
            return None
        args = _prepare_window_columns(df, cpu_cores=cpu_cores)
        values = _extract_feature_vector_py(*args)
        return _values_to_dataframe(values)
    except Exception as e:
        print(f"Feature Extraction Error: {e}")
        return None


def extract_features(df: pd.DataFrame, cpu_cores: int | None = None) -> pd.DataFrame | None:
    """
    Extracts the 22-feature statistical vector from a sliding window telemetry DataFrame.
    Uses the compiled Rust PyO3 extension (`focusos_kernel`) when available, with an
    automatic pure-Python fallback (`extract_features_py`).
    """
    try:
        if df is None or df.empty:
            return None
        args = _prepare_window_columns(df, cpu_cores=cpu_cores)
        rk = get_rust_kernel()
        if rk is not None:
            values = rk.extract_features_rs(*args)
        else:
            values = _extract_feature_vector_py(*args)
        return _values_to_dataframe(values)
    except Exception as e:
        print(f"Feature Extraction Error: {e}")
        return None


def extract_features_from_db(
    db_path: str = DB_PATH,
    limit: int = SLIDING_WIND_N,
    cpu_cores: int | None = None,
) -> tuple[pd.DataFrame | None, int]:
    """
    Direct indexed SQLite-to-Rust 22-feature extraction without materializing a
    58-column intermediate DataFrame. Returns `(features_df, row_count)`.
    """
    import sqlite3

    cores = max(1, int(cpu_cores or os.cpu_count() or 4))
    try:
        conn = get_cached_read_connection(db_path)
        fetched = conn.execute(_FAST_DB_SQL, (int(limit),)).fetchall()
        row_count = len(fetched)
        if row_count == 0:
            return None, 0

        fetched.reverse()
        cols_uz = list(zip(*fetched))
        ts_col = cols_uz[0]
        if row_count >= 2:
            t0 = _parse_ts_seconds(ts_col[0])
            t1 = _parse_ts_seconds(ts_col[-1])
            dt = max(1.0, float(t1 - t0)) if (t0 is not None and t1 is not None) else float(row_count)
        else:
            dt = 1.0

        proc_list = [
            v if isinstance(v, str) else ("" if v is None else str(v))
            for v in cols_uz[1]
        ]
        nan = float("nan")
        float_cols = [
            [nan if v is None else float(v) for v in col]
            for col in cols_uz[2:]
        ]

        rk = get_rust_kernel()
        if rk is not None:
            values = rk.extract_features_rs(dt, cores, *float_cols, proc_list)
        else:
            values = _extract_feature_vector_py(dt, cores, *float_cols, proc_list)
        return _values_to_dataframe(values), row_count
    except sqlite3.OperationalError:
        # Legacy DB table missing newer columns: fall back cleanly to generic DataFrame path
        window_df = get_window_from_db(db_path=db_path, limit=limit)
        if window_df is None or window_df.empty:
            return None, 0
        return extract_features(window_df, cpu_cores=cpu_cores), len(window_df)
    except Exception as e:
        print(f"DB Feature Extraction Error: {e}")
        return None, 0


if __name__ == "__main__":
    print("Fetching window from database...")
    window = get_window_from_db()
    if window is not None:
        feats = extract_features(window)
        if feats is not None:
            print(feats)
    else:
        print("Not enough data or database empty.")
