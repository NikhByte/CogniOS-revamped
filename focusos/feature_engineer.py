"""
FocusOS Statistical Feature Engineering Module
Computes 22-feature statistical vector from live sliding telemetry window
for 7-class XGBoost Workload Classifier inference, accelerated via Rust PyO3
(`focusos_kernel`) with an exact pure-Python fallback (`extract_features_py`).
"""

from __future__ import annotations

from datetime import datetime, timezone
import json
import math
import os
import re
import sqlite3
import sys
import time

import numpy as np
import pandas as pd

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config import DB_PATH, SLIDING_WIND_N
from focusos.kernel import get_rust_kernel
from focusos.sliding_window import (
    MAX_SESSION_GAP_SEC,
    MAX_WINDOW_STALE_SEC,
    get_cached_read_connection,
    get_window_from_db,
)
from utils.helpers import contiguous_suffix_start_index, to_utc_epoch

MAX_FEATURE_GAP_SEC = MAX_SESSION_GAP_SEC

# Monotonic cumulative kernel counters that reset on OS reboot or interface reset.
MONOTONIC_COUNTER_COLUMNS = (
    "net_bytes_sent",
    "net_bytes_recv",
    "net_bytes_received",
    "net_packets_sent",
    "net_packets_recv",
    "disk_read_time",
    "disk_write_time",
    "disk_read_bytes",
    "disk_write_bytes",
    "cpu_ctx_switches",
    "cpu_user_time",
    "cpu_system_time",
    "cpu_idle_time",
    "cpu_busy_time",
)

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
    io_psi_some_avg10,
    net_packets_sent,
    net_packets_recv,
    disk_read_time,
    disk_write_time,
    cpu_idle_time,
    cpu_busy_time
FROM layer1_sys
ORDER BY id DESC
LIMIT ?
"""

_FAST_DB_MONOTONIC_COL_INDICES = (5, 6, 14, 15, 16, 20, 21, 22, 23, 24, 25)


def _raw_col_to_float_list(df: pd.DataFrame, idx: int) -> list[float]:
    arr = df._get_column_array(idx)
    dtype_kind = getattr(arr.dtype, "kind", "")
    if dtype_kind == "f":
        return arr.tolist()
    if dtype_kind in ("i", "u", "b"):
        return arr.astype(np.float64, copy=False).tolist()
    return (
        pd.to_numeric(df.iloc[:, idx], errors="coerce")
        .to_numpy(dtype=np.float64, na_value=np.nan)
        .tolist()
    )


def _parse_ts_epoch(ts) -> float | None:
    """Fast UTC epoch parser using datetime.fromisoformat with fallback to shared to_utc_epoch."""
    if isinstance(ts, str):
        s = ts.strip()
        if s:
            try:
                dt_obj = datetime.fromisoformat(s[:-1] + "+00:00" if s.endswith(("Z", "z")) else s)
                if dt_obj.tzinfo is None:
                    dt_obj = dt_obj.replace(tzinfo=timezone.utc)
                return dt_obj.timestamp()
            except ValueError:
                pass
    return to_utc_epoch(ts)


def _compute_contiguous_cut(
    df: pd.DataFrame,
    col_map: dict[str, int],
    n_rows: int,
    max_gap_sec: float = MAX_FEATURE_GAP_SEC,
    extracted_cache: dict[int, list[float]] | None = None,
) -> tuple[int, list[float | None] | None]:
    """Compute contiguous suffix start index and parsed UTC epochs without redundant DataFrame copies."""
    cut_idx = 0
    epochs: list[float | None] | None = None

    ts_col_idx = col_map.get("timestamp")
    if ts_col_idx is not None and n_rows > 1:
        cached_epochs = df.attrs.get("_utc_epochs")
        if isinstance(cached_epochs, list) and len(cached_epochs) == n_rows:
            epochs = cached_epochs
        else:
            ts_vals = df._get_column_array(ts_col_idx).tolist()
            epochs = [_parse_ts_epoch(ts) for ts in ts_vals]
        n_ep = len(epochs)
        last_ep = epochs[-1]
        if last_ep is not None and math.isfinite(last_ep):
            for i in range(n_ep - 1, 0, -1):
                curr_ep = epochs[i]
                prev_ep = epochs[i - 1]
                if curr_ep is None or prev_ep is None:
                    cut_idx = i
                    break
                gap = curr_ep - prev_ep
                if gap < 0.0 or gap > max_gap_sec:
                    cut_idx = i
                    break
        elif any(e is not None for e in epochs):
            cut_idx = n_rows

    if n_rows > 1 and cut_idx < n_rows:
        isfinite = math.isfinite
        for col in MONOTONIC_COUNTER_COLUMNS:
            idx = col_map.get(col)
            if idx is None or cut_idx >= n_rows - 1:
                continue
            vals = _raw_col_to_float_list(df, idx)
            if extracted_cache is not None:
                extracted_cache[idx] = vals
            stop_i = max(0, cut_idx)
            for i in range(n_rows - 1, stop_i, -1):
                curr = vals[i]
                prev = vals[i - 1]
                if (curr < prev - 1e-9) and isfinite(curr) and isfinite(prev):
                    cut_idx = i
                    break

    return cut_idx, epochs


def truncate_contiguous_window(df: pd.DataFrame, max_gap_sec: float = MAX_FEATURE_GAP_SEC) -> pd.DataFrame:
    """
    Slice a chronological telemetry DataFrame to its latest contiguous session suffix,
    dropping rows prior to >max_gap_sec suspend/stop gaps or monotonic counter rollbacks.
    """
    if df is None or df.empty:
        return df

    n_rows = len(df)
    col_map = {name: idx for idx, name in enumerate(df.columns)}
    cut_idx, _ = _compute_contiguous_cut(df, col_map, n_rows, max_gap_sec=max_gap_sec)

    if cut_idx >= n_rows:
        return df.iloc[0:0].reset_index(drop=True)
    if cut_idx > 0:
        return df.iloc[cut_idx:].reset_index(drop=True)
    return df


def _col_to_float_list_fast(
    df: pd.DataFrame,
    col_map: dict[str, int],
    eff_n: int,
    cut_idx: int,
    extracted_cache: dict[int, list[float]],
    *candidates: str,
) -> list[float]:
    isfinite = math.isfinite
    for col in candidates:
        idx = col_map.get(col)
        if idx is None:
            continue
        vals = extracted_cache.get(idx)
        if vals is None:
            vals = _raw_col_to_float_list(df, idx)
        if cut_idx > 0:
            vals = vals[cut_idx:]
        if any(isfinite(v) for v in vals):
            return vals
    return [float("nan")] * eff_n


def _col_to_str_list_fast(df: pd.DataFrame, col_map: dict[str, int], cut_idx: int, col: str) -> list[str]:
    idx = col_map.get(col)
    if idx is None:
        return []
    raw_vals = df._get_column_array(idx).tolist()
    if cut_idx > 0:
        raw_vals = raw_vals[cut_idx:]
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
    seen_strings: set[str] = set()

    for raw in process_strings:
        trimmed = raw.strip()
        if not trimmed or trimmed in seen_strings:
            continue
        seen_strings.add(trimmed)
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
    extracted_cache: dict[int, list[float]] = {}
    cut_idx, epochs = _compute_contiguous_cut(df, col_map, n, extracted_cache=extracted_cache)
    eff_n = n - cut_idx
    if eff_n <= 0:
        return None

    if eff_n <= 1:
        dt = 1.0
    elif epochs is not None:
        t0 = epochs[cut_idx]
        t1 = epochs[n - 1]
        dt = max(1.0, float(t1 - t0)) if (t0 is not None and t1 is not None) else float(eff_n)
    else:
        dt = float(eff_n)

    return (
        dt,
        cores,
        _col_to_float_list_fast(df, col_map, eff_n, cut_idx, extracted_cache, "cpu_usage_percent"),
        _col_to_float_list_fast(df, col_map, eff_n, cut_idx, extracted_cache, "memory_percent"),
        _col_to_float_list_fast(df, col_map, eff_n, cut_idx, extracted_cache, "swap_percent"),
        _col_to_float_list_fast(df, col_map, eff_n, cut_idx, extracted_cache, "net_bytes_sent"),
        _col_to_float_list_fast(df, col_map, eff_n, cut_idx, extracted_cache, "net_bytes_recv", "net_bytes_received"),
        _col_to_float_list_fast(df, col_map, eff_n, cut_idx, extracted_cache, "net_rate_mb_s"),
        _col_to_float_list_fast(df, col_map, eff_n, cut_idx, extracted_cache, "udp_tcp_ratio"),
        _col_to_float_list_fast(df, col_map, eff_n, cut_idx, extracted_cache, "disk_read_mb_s", "disk_read"),
        _col_to_float_list_fast(df, col_map, eff_n, cut_idx, extracted_cache, "disk_write_mb_s", "disk_write"),
        _col_to_float_list_fast(df, col_map, eff_n, cut_idx, extracted_cache, "total_processes"),
        _col_to_float_list_fast(df, col_map, eff_n, cut_idx, extracted_cache, "num_threads"),
        _col_to_float_list_fast(df, col_map, eff_n, cut_idx, extracted_cache, "load_avg_1", "load_avg1"),
        _col_to_float_list_fast(df, col_map, eff_n, cut_idx, extracted_cache, "cpu_ctx_switches"),
        _col_to_float_list_fast(df, col_map, eff_n, cut_idx, extracted_cache, "cpu_user_time"),
        _col_to_float_list_fast(df, col_map, eff_n, cut_idx, extracted_cache, "cpu_system_time"),
        _col_to_float_list_fast(df, col_map, eff_n, cut_idx, extracted_cache, "cpu_psi_some_avg10", "psi_metrics_cpu"),
        _col_to_float_list_fast(df, col_map, eff_n, cut_idx, extracted_cache, "memory_psi_some_avg10", "memory_psi_full_avg10", "psi_metrics_mem"),
        _col_to_float_list_fast(df, col_map, eff_n, cut_idx, extracted_cache, "io_psi_some_avg10", "psi_metrics_io"),
        _col_to_str_list_fast(df, col_map, cut_idx, "process_data"),
    )


def _values_to_dataframe(values: list[float]) -> pd.DataFrame:
    arr = np.ascontiguousarray([values], dtype=np.float64)
    df = pd.DataFrame(
        arr,
        columns=_FEATURE_INDEX,
        copy=False,
    )
    df.attrs["_raw_row"] = arr
    return df


def extract_features_py(df: pd.DataFrame, cpu_cores: int | None = None) -> pd.DataFrame | None:
    """Pure-Python reference implementation of 22-feature sliding-window extraction."""
    try:
        if df is None or df.empty:
            return None
        args = _prepare_window_columns(df, cpu_cores=cpu_cores)
        if args is None:
            return None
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
        if args is None:
            return None
        rk = get_rust_kernel()
        if rk is not None:
            values = rk.extract_features_rs(*args)
        else:
            values = _extract_feature_vector_py(*args)
        return _values_to_dataframe(values)
    except Exception as e:
        print(f"Feature Extraction Error: {e}")
        return None


def extract_features_from_db_with_status(
    db_path: str = DB_PATH,
    limit: int = SLIDING_WIND_N,
    cpu_cores: int | None = None,
    *,
    max_stale_sec: float | None = None,
    max_gap_sec: float = MAX_FEATURE_GAP_SEC,
    min_rows: int = 1,
    now=None,
) -> tuple[pd.DataFrame | None, int, str]:
    """
    Direct SQLite-to-Rust 22-feature extraction enforcing optional staleness,
    contiguous session suffix truncation, and monotonic counter rollback guards.
    Returns `(features_df, sample_count, status)`.
    """
    cores = max(1, int(cpu_cores or os.cpu_count() or 4))
    try:
        conn = get_cached_read_connection(db_path)
        fetched = conn.execute(_FAST_DB_SQL, (int(limit),)).fetchall()
        row_count = len(fetched)
        if row_count == 0:
            return None, 0, "empty_window"

        fetched.reverse()
        cols_uz = list(zip(*fetched))
        ts_col = cols_uz[0]
        epochs = [to_utc_epoch(ts) for ts in ts_col]

        if max_stale_sec is not None:
            ref_now = time.time() if now is None else to_utc_epoch(now)
            latest_epoch = epochs[-1] if epochs else None
            if latest_epoch is None or ref_now is None or (ref_now - latest_epoch) > max_stale_sec:
                return None, 0, "stale_window"

        cut_idx = 0
        if row_count > 1:
            if any(e is not None for e in epochs):
                cut_idx = max(cut_idx, contiguous_suffix_start_index(epochs, max_gap_sec=max_gap_sec))
            for col_i in _FAST_DB_MONOTONIC_COL_INDICES:
                if cut_idx >= row_count - 1:
                    break
                c_vals = cols_uz[col_i]
                stop_i = max(0, cut_idx)
                for i in range(row_count - 1, stop_i, -1):
                    curr_raw = c_vals[i]
                    prev_raw = c_vals[i - 1]
                    if curr_raw is None or prev_raw is None:
                        continue
                    curr = float(curr_raw)
                    prev = float(prev_raw)
                    if math.isfinite(curr) and math.isfinite(prev) and (curr < prev - 1e-9):
                        cut_idx = max(cut_idx, i)
                        break

        eff_count = row_count - cut_idx
        if eff_count <= 0:
            return None, 0, "insufficient_window"
        if eff_count < min_rows:
            return None, eff_count, "insufficient_window"

        if eff_count >= 2:
            t0 = epochs[cut_idx]
            t1 = epochs[-1]
            dt = max(1.0, float(t1 - t0)) if (t0 is not None and t1 is not None) else float(eff_count)
        else:
            dt = 1.0

        proc_slice = cols_uz[1][cut_idx:] if cut_idx > 0 else cols_uz[1]
        proc_list = [
            v if isinstance(v, str) else ("" if v is None else str(v))
            for v in proc_slice
        ]
        nan = float("nan")
        float_cols = [
            [nan if v is None else float(v) for v in (col[cut_idx:] if cut_idx > 0 else col)]
            for col in cols_uz[2:20]
        ]

        rk = get_rust_kernel()
        if rk is not None:
            values = rk.extract_features_rs(dt, cores, *float_cols, proc_list)
        else:
            values = _extract_feature_vector_py(dt, cores, *float_cols, proc_list)
        return _values_to_dataframe(values), eff_count, "ok"
    except sqlite3.OperationalError:
        # Legacy DB table missing newer columns: fall back cleanly to generic DataFrame path
        window_df = get_window_from_db(
            db_path=db_path,
            limit=limit,
            max_stale_sec=max_stale_sec,
            max_gap_sec=max_gap_sec,
            now=now,
        )
        if window_df is None or window_df.empty:
            return None, 0, "empty_window"
        window_df = truncate_contiguous_window(window_df, max_gap_sec=max_gap_sec)
        if window_df is None or len(window_df) < min_rows:
            return None, 0 if window_df is None else len(window_df), "insufficient_window"
        feats = extract_features(window_df, cpu_cores=cpu_cores)
        if feats is None or feats.empty:
            return None, len(window_df), "feature_extraction_failed"
        return feats, len(window_df), "ok"
    except Exception as e:
        print(f"DB Feature Extraction Error: {e}")
        return None, 0, "error"


def extract_features_from_db(
    db_path: str = DB_PATH,
    limit: int = SLIDING_WIND_N,
    cpu_cores: int | None = None,
    *,
    max_stale_sec: float | None = None,
    max_gap_sec: float = MAX_FEATURE_GAP_SEC,
    min_rows: int = 1,
    now=None,
) -> tuple[pd.DataFrame | None, int]:
    """
    Direct SQLite-to-Rust 22-feature extraction without materializing a
    58-column intermediate DataFrame. Returns `(features_df, row_count)`.
    """
    feats_df, eff_count, _status = extract_features_from_db_with_status(
        db_path=db_path,
        limit=limit,
        cpu_cores=cpu_cores,
        max_stale_sec=max_stale_sec,
        max_gap_sec=max_gap_sec,
        min_rows=min_rows,
        now=now,
    )
    return feats_df, eff_count


if __name__ == "__main__":
    print("Fetching window from database...")
    window = get_window_from_db(max_stale_sec=MAX_WINDOW_STALE_SEC)
    if window is not None:
        feats = extract_features(window)
        if feats is not None:
            print(feats)
    else:
        print("Not enough data or database empty.")
