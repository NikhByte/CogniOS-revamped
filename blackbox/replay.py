"""Unified vectorized NumPy replay, baseline Z-score analysis, and event building for BlackBox."""
import threading
import time
from datetime import datetime
import numpy as np
import config
from blackbox.recorder import get_window_rows
from focusos.kernel import get_rust_kernel

CPU_STD_FLOOR = 0.5
DISK_STD_FLOOR = 0.5
MEM_STD_FLOOR = 0.2
SWAP_STD_FLOOR = 0.2

WARMUP_MIN_SAMPLES = 120
CPU_WARMUP_STD_FLOOR = 5.0
DISK_WARMUP_STD_FLOOR = 2.0
MEM_WARMUP_STD_FLOOR = 2.5
SWAP_WARMUP_STD_FLOOR = 2.0

_replay_tls = threading.local()


def _extract_float_array(rows: list[dict], key: str) -> np.ndarray:
    """Extracts a float64 NumPy array for `key`, preserving NaN where row values are None."""
    return np.fromiter(
        (float(v) if (v := r.get(key)) is not None else np.nan for r in rows),
        dtype=np.float64,
        count=len(rows),
    )


def _compute_baseline(
    raw: np.ndarray,
    n_base: int,
    std_floor: float,
    fill_with_mean: bool = False,
    warmup_floor: float | None = None,
) -> tuple[float, float, np.ndarray]:
    """Computes initial-window baseline (mean, floored std) with cold-start smoothing for n < 120."""
    is_warmup = raw.size < WARMUP_MIN_SAMPLES and warmup_floor is not None
    eff_floor = max(std_floor, float(warmup_floor)) if is_warmup else std_floor

    base_slice = raw[:n_base]
    valid_base = base_slice[~np.isnan(base_slice)]
    valid_all = raw[~np.isnan(raw)]
    if valid_base.size > 0:
        mean = float(np.mean(valid_base))
        base_std = float(np.std(valid_base))
    else:
        mean = float(np.mean(valid_all)) if valid_all.size > 0 else 0.0
        base_std = 0.0

    if is_warmup and valid_all.size >= 2:
        std = max(base_std, float(np.std(valid_all)), eff_floor)
    else:
        std = max(base_std, eff_floor)

    fill_val = mean if fill_with_mean else 0.0
    vals = np.where(np.isnan(raw), fill_val, raw)
    return mean, std, vals


def _sustained_mask(cond: np.ndarray, ts: np.ndarray, sustained_sec: float, sustained_ratio: float) -> np.ndarray:
    """Vectorized sliding-window sustained-ratio filter over `ts` (`O(N log N)`, zero Python loops)."""
    n = cond.size
    if n == 0 or not np.any(cond):
        return np.zeros(n, dtype=bool)
    if sustained_sec <= 0.0:
        return cond.copy()

    # Estimate sampling cadence so a 30-sample 1 Hz window (span = 29.0s) qualifies at sustained_sec = 30
    if n >= 2:
        pos_diffs = np.diff(ts)
        pos_diffs = pos_diffs[pos_diffs > 0]
        median_dt = float(np.median(pos_diffs)) if pos_diffs.size > 0 else 1.0
    else:
        median_dt = 1.0
    median_dt = min(max(median_dt, 0.0), 5.0)

    # Window (ts[i] - sustained_sec, ts[i]] contains all samples in the trailing `sustained_sec` interval
    left_idx = np.searchsorted(ts, ts - sustained_sec, side="right")
    right_idx = np.arange(1, n + 1, dtype=np.int64)
    win_counts = np.maximum(1, right_idx - left_idx)

    prefix = np.empty(n + 1, dtype=np.int64)
    prefix[0] = 0
    np.cumsum(cond.astype(np.int64), out=prefix[1:])
    true_counts = prefix[right_idx] - prefix[left_idx]

    ratios = true_counts / win_counts
    min_elapsed = max(0.0, sustained_sec - median_dt - 1e-6)
    has_full_window = (ts - ts[0]) >= min_elapsed
    return cond & has_full_window & (ratios >= sustained_ratio - 1e-9)


def _pre_run_values(cond: np.ndarray, vals: np.ndarray) -> np.ndarray:
    """Vectorized lookup of the value immediately preceding each contiguous True run in `cond`."""
    n = vals.size
    if n == 0:
        return vals
    is_run_start = np.empty(n, dtype=bool)
    is_run_start[0] = bool(cond[0])
    if n > 1:
        is_run_start[1:] = cond[1:] & ~cond[:-1]

    # Forward-fill the index of the most recent run start
    idx = np.arange(n, dtype=np.int64)
    start_markers = np.where(is_run_start, idx, 0)
    run_start_idx = np.maximum.accumulate(start_markers)
    prev_idx = np.maximum(0, run_start_idx - 1)
    return vals[prev_idx]


def _array_trend(raw_arr) -> str:
    arr = np.asarray(raw_arr, dtype=np.float64)
    valid = arr[~np.isnan(arr)]
    if valid.size < 2:
        return "N/A"
    start, end = float(valid[0]), float(valid[-1])
    direction = "↑" if end > start + 2 else "↓" if end < start - 2 else "→ stable"
    return f"{start:.1f}% → {end:.1f}% ({direction})"


def analyze_window_numpy(rows: list[dict], series_limit: int = 60) -> dict:
    """
    Unified vectorized NumPy analysis computing baselines, floored standard deviations,
    Z-score series, sustained anomaly events, deduplicated causal chain, and trend summary.
    """
    n = len(rows)
    if n == 0:
        return {
            "total_rows": 0,
            "cpu_baseline": 0.0,
            "cpu_std": CPU_STD_FLOOR,
            "mem_baseline": 0.0,
            "mem_std": MEM_STD_FLOOR,
            "disk_baseline": 0.0,
            "disk_std": DISK_STD_FLOOR,
            "swap_baseline": 0.0,
            "swap_std": SWAP_STD_FLOOR,
            "series_raw_ts": [],
            "raw_cpu": [],
            "raw_mem": [],
            "z_scores": [],
            "mem_z_scores": [],
            "max_z": 0.0,
            "events": [],
            "chain": [],
            "timeline_text": _format_chain([]),
            "trend_summary": "No data.",
        }

    z_threshold = float(getattr(config, "BLACKBOX_Z_THRESHOLD", 2.8))
    slope_threshold = float(getattr(config, "BLACKBOX_SLOPE_THRESHOLD", 0.003))
    sustained_sec = float(getattr(config, "BLACKBOX_SUSTAINED_SEC", 30))
    sustained_ratio = float(getattr(config, "BLACKBOX_SUSTAINED_RATIO", 0.6))
    trend_window = float(getattr(config, "BLACKBOX_TREND_WINDOW", 600))
    cpu_critical = float(getattr(config, "BLACKBOX_CPU_CRITICAL", 90.0))
    mem_critical = float(getattr(config, "BLACKBOX_MEM_CRITICAL", 90.0))
    zombie_limit = int(getattr(config, "BLACKBOX_ZOMBIE_LIMIT", 10))
    temp_critical = float(getattr(config, "BLACKBOX_TEMP_CRITICAL", 85.0))
    swap_critical = float(getattr(config, "BLACKBOX_SWAP_CRITICAL", 80.0))

    time_str_cache: dict[int, str] = {}

    def _fmt_time(idx: int) -> tuple[float, str]:
        t_raw = rows[idx].get("timestamp", 0) or 0
        if idx not in time_str_cache:
            time_str_cache[idx] = (
                datetime.fromtimestamp(float(t_raw)).strftime("%H:%M:%S")
                if t_raw
                else "??:??"
            )
        return float(t_raw) if t_raw else 0.0, time_str_cache[idx]

    rk = get_rust_kernel()
    if rk is not None and hasattr(rk, "blackbox_analyze_metrics_rs"):
        # Transpose once in C via float64 array (coerces None -> NaN without 14,400 NumPy __setitem__ calls)
        row_tuples = [
            (
                r.get("timestamp"),
                r.get("cpu_usage_percent"),
                r.get("memory_percent"),
                r.get("disk_read"),
                r.get("swap_percent"),
                r.get("total_processes"),
                r.get("zombie_processes"),
                r.get("avg_temp"),
            )
            for r in rows
        ]
        packed = np.ascontiguousarray(np.asarray(row_tuples, dtype="<f8").T)
        cpu_list = packed[1]
        mem_list = packed[2]
        swap_list = packed[4]

        rs_out = rk.blackbox_analyze_metrics_rs(
            n,
            packed.tobytes(),
            int(series_limit or 0),
            z_threshold,
            slope_threshold,
            sustained_sec,
            sustained_ratio,
            trend_window,
            cpu_critical,
            mem_critical,
            float(zombie_limit),
            temp_critical,
            swap_critical,
        )
        cpu_mean_raw = float(rs_out["cpu_mean_raw"])
        cpu_std = float(rs_out["cpu_std"])
        mem_mean_raw = float(rs_out["mem_mean_raw"])
        disk_mean_raw = float(rs_out["disk_mean_raw"])
        high_cpu_thresh = cpu_mean_raw + (z_threshold + 1.0) * cpu_std
        tail_start = int(rs_out["tail_start"])
        series_raw_ts = (
            [rows[idx].get("timestamp") for idx in range(tail_start, n)]
            if tail_start < n
            else []
        )

        events: list[dict] = []
        for idx, code, c_val, p_val, slope in rs_out["raw_events"]:
            t_val, t_str = _fmt_time(idx)
            if code == 0:
                events.append({
                    "time": t_str,
                    "timestamp": t_val,
                    "type": "cpu_spike",
                    "detail": f"CPU spike: {p_val:.0f}% → {c_val:.0f}% (baseline {cpu_mean_raw:.0f}%)",
                    "severity": "high" if (c_val >= cpu_critical or c_val > high_cpu_thresh) else "medium",
                })
            elif code == 1:
                events.append({
                    "time": t_str,
                    "timestamp": t_val,
                    "type": "memory_growth",
                    "detail": f"Memory spike: {p_val:.0f}% → {c_val:.0f}% (baseline {mem_mean_raw:.0f}%)",
                    "severity": "high" if c_val >= mem_critical else "medium",
                })
            elif code == 2:
                events.append({
                    "time": t_str,
                    "timestamp": t_val,
                    "type": "memory_leak",
                    "detail": f"Memory slowly climbing at {slope:.4f}%/s over window — possible leak",
                    "severity": "high",
                })
            elif code == 3:
                events.append({
                    "time": t_str,
                    "timestamp": t_val,
                    "type": "process_explosion",
                    "detail": f"Process count jumped: {int(round(p_val))} → {int(round(c_val))}",
                    "severity": "high",
                })
            elif code == 4:
                events.append({
                    "time": t_str,
                    "timestamp": t_val,
                    "type": "zombie_buildup",
                    "detail": f"{int(round(c_val))} zombie processes detected",
                    "severity": "medium",
                })
            elif code == 5:
                events.append({
                    "time": t_str,
                    "timestamp": t_val,
                    "type": "io_storm",
                    "detail": f"Disk read spike: {c_val:.1f} MB/s (baseline {disk_mean_raw:.1f} MB/s)",
                    "severity": "high",
                })
            elif code == 6:
                events.append({
                    "time": t_str,
                    "timestamp": t_val,
                    "type": "swap_spike",
                    "detail": f"Swap jumped: {p_val:.0f}% → {c_val:.0f}%",
                    "severity": "high" if c_val >= swap_critical else "medium",
                })
            elif code == 7:
                events.append({
                    "time": t_str,
                    "timestamp": t_val,
                    "type": "thermal_spike",
                    "detail": f"Thermal critical: {c_val:.1f}°C (limit {temp_critical:.0f}°C)",
                    "severity": "high",
                })

        if len(events) > 1:
            events.sort(key=lambda e: e.get("timestamp", 0))
        chain = _build_chain(events, min_gap_sec=max(1.0, sustained_sec))
        trend_summary = (
            f"CPU: {_array_trend(cpu_list)} | "
            f"Memory: {_array_trend(mem_list)} | "
            f"Swap: {_array_trend(swap_list)} | "
            f"Load avg: {rows[-1].get('load_avg1', 'N/A')}"
        )
        return {
            "total_rows": n,
            "cpu_baseline": rs_out["cpu_baseline"],
            "cpu_std": rs_out["cpu_std"],
            "mem_baseline": rs_out["mem_baseline"],
            "mem_std": rs_out["mem_std"],
            "disk_baseline": rs_out["disk_baseline"],
            "disk_std": rs_out["disk_std"],
            "swap_baseline": rs_out["swap_baseline"],
            "swap_std": rs_out["swap_std"],
            "series_raw_ts": series_raw_ts,
            "raw_cpu": rs_out["raw_cpu"],
            "raw_mem": rs_out["raw_mem"],
            "z_scores": rs_out["z_scores"],
            "mem_z_scores": rs_out["mem_z_scores"],
            "max_z": rs_out["max_z"],
            "events": events,
            "chain": chain,
            "timeline_text": _format_chain(chain),
            "trend_summary": trend_summary,
        }

    raw_ts = _extract_float_array(rows, "timestamp")
    if np.any(np.isnan(raw_ts)):
        # Monotonic fallback indices if any row lacked a numeric timestamp
        fallback_ts = np.arange(n, dtype=np.float64)
        ts = np.where(np.isnan(raw_ts), fallback_ts, raw_ts)
    else:
        ts = raw_ts

    raw_cpu = _extract_float_array(rows, "cpu_usage_percent")
    raw_mem = _extract_float_array(rows, "memory_percent")
    raw_disk = _extract_float_array(rows, "disk_read")
    raw_swap = _extract_float_array(rows, "swap_percent")
    raw_proc = _extract_float_array(rows, "total_processes")
    raw_zombie = _extract_float_array(rows, "zombie_processes")
    raw_temp = _extract_float_array(rows, "avg_temp")

    n_base = min(n, max(10, n // 5))
    cpu_mean, cpu_std, cpu_vals = _compute_baseline(raw_cpu, n_base, CPU_STD_FLOOR, fill_with_mean=True, warmup_floor=CPU_WARMUP_STD_FLOOR)
    mem_mean, mem_std, mem_vals = _compute_baseline(raw_mem, n_base, MEM_STD_FLOOR, fill_with_mean=True, warmup_floor=MEM_WARMUP_STD_FLOOR)
    disk_mean, disk_std, disk_vals = _compute_baseline(raw_disk, n_base, DISK_STD_FLOOR, fill_with_mean=False, warmup_floor=DISK_WARMUP_STD_FLOOR)
    swap_mean, swap_std, swap_vals = _compute_baseline(raw_swap, n_base, SWAP_STD_FLOOR, fill_with_mean=False, warmup_floor=SWAP_WARMUP_STD_FLOOR)

    cpu_z = (cpu_vals - cpu_mean) / cpu_std
    mem_z = (mem_vals - mem_mean) / mem_std
    disk_z = (disk_vals - disk_mean) / disk_std
    swap_z = (swap_vals - swap_mean) / swap_std

    # Slice Z-score chart series from the exact same window arrays
    if n >= 3:
        tail_n = min(max(1, int(series_limit)), n) if series_limit else n
        sl = slice(n - tail_n, n)
        series_raw_ts = [rows[idx].get("timestamp") for idx in range(n - tail_n, n)]
        series_raw_cpu = np.round(cpu_vals[sl], 1).tolist()
        series_raw_mem = np.round(mem_vals[sl], 1).tolist()
        series_cpu_z = np.round(cpu_z[sl], 2).tolist()
        series_mem_z = np.round(mem_z[sl], 2).tolist()
        max_z = max((abs(z) for z in series_cpu_z + series_mem_z), default=0.0)
    else:
        series_raw_ts = []
        series_raw_cpu = []
        series_raw_mem = []
        series_cpu_z = []
        series_mem_z = []
        max_z = 0.0

    events: list[dict] = []
    if n >= 10:
        # 1. CPU spike (vectorized Z-score / critical threshold + sustained ratio)
        cpu_cond = (cpu_z > z_threshold) | (cpu_vals >= cpu_critical)
        cpu_cond[0] = False
        cpu_sust = _sustained_mask(cpu_cond, ts, sustained_sec, sustained_ratio)
        if np.any(cpu_sust):
            cpu_prev = _pre_run_values(cpu_cond, cpu_vals)
            high_thresh = cpu_mean + (z_threshold + 1.0) * cpu_std
            for idx in np.flatnonzero(cpu_sust):
                i = int(idx)
                t_val, t_str = _fmt_time(i)
                c_cpu = float(cpu_vals[i])
                p_cpu = float(cpu_prev[i])
                events.append({
                    "time": t_str,
                    "timestamp": t_val,
                    "type": "cpu_spike",
                    "detail": f"CPU spike: {p_cpu:.0f}% → {c_cpu:.0f}% (baseline {cpu_mean:.0f}%)",
                    "severity": "high" if (c_cpu >= cpu_critical or c_cpu > high_thresh) else "medium",
                })

        # 2. Memory growth spike (vectorized Z-score / critical threshold + sustained ratio)
        mem_cond = (mem_z > z_threshold) | (mem_vals >= mem_critical)
        mem_cond[0] = False
        mem_sust = _sustained_mask(mem_cond, ts, sustained_sec, sustained_ratio)
        if np.any(mem_sust):
            mem_prev = _pre_run_values(mem_cond, mem_vals)
            for idx in np.flatnonzero(mem_sust):
                i = int(idx)
                t_val, t_str = _fmt_time(i)
                c_mem = float(mem_vals[i])
                p_mem = float(mem_prev[i])
                events.append({
                    "time": t_str,
                    "timestamp": t_val,
                    "type": "memory_growth",
                    "detail": f"Memory spike: {p_mem:.0f}% → {c_mem:.0f}% (baseline {mem_mean:.0f}%)",
                    "severity": "high" if c_mem >= mem_critical else "medium",
                })

        # 3. Memory leak — vectorized linear regression over BLACKBOX_TREND_WINDOW
        valid_mem_mask = ~np.isnan(raw_mem)
        if np.count_nonzero(valid_mem_mask) >= 10:
            t_valid = ts[valid_mem_mask]
            m_valid = raw_mem[valid_mem_mask]
            if trend_window > 0 and (t_valid[-1] - t_valid[0]) > trend_window:
                win_start_idx = int(np.searchsorted(t_valid, t_valid[-1] - trend_window, side="left"))
                if t_valid.size - win_start_idx >= 10:
                    t_fit = t_valid[win_start_idx:]
                    m_fit = m_valid[win_start_idx:]
                else:
                    t_fit = t_valid
                    m_fit = m_valid
            else:
                t_fit = t_valid
                m_fit = m_valid

            span_sec = float(t_fit[-1] - t_fit[0])
            if span_sec >= max(9.0, sustained_sec - 1.0):
                t_centered = t_fit - float(np.mean(t_fit))
                m_centered = m_fit - float(np.mean(m_fit))
                denom = float(np.dot(t_centered, t_centered))
                if denom > 0.0:
                    slope = float(np.dot(t_centered, m_centered) / denom)
                    ss_tot = float(np.dot(m_centered, m_centered))
                    r_sq = float((slope * slope * denom) / ss_tot) if ss_tot > 1e-9 else 0.0
                    net_climb = float(m_fit[-1] - m_fit[0])
                    if slope > slope_threshold and net_climb >= 1.0 and r_sq >= max(0.5, sustained_ratio - 0.1):
                        t_val, t_str = _fmt_time(n - 1)
                        events.append({
                            "time": t_str,
                            "timestamp": t_val,
                            "type": "memory_leak",
                            "detail": f"Memory slowly climbing at {slope:.4f}%/s over window — possible leak",
                            "severity": "high",
                        })

        # 4. Process explosion (sustained elevation > 30 processes above baseline)
        valid_proc = raw_proc[:n_base][~np.isnan(raw_proc[:n_base])]
        proc_base = float(np.mean(valid_proc)) if valid_proc.size > 0 else 0.0
        proc_vals = np.where(np.isnan(raw_proc), proc_base, raw_proc)
        proc_step = np.zeros(n, dtype=np.float64)
        proc_step[1:] = proc_vals[1:] - proc_vals[:-1]
        proc_cond = ((proc_vals - proc_base) > 30.0) | (proc_step > 30.0)
        proc_cond[0] = False
        proc_sust = _sustained_mask(proc_cond, ts, sustained_sec, sustained_ratio)
        if np.any(proc_sust):
            proc_prev = _pre_run_values(proc_cond, proc_vals)
            for idx in np.flatnonzero(proc_sust):
                i = int(idx)
                t_val, t_str = _fmt_time(i)
                events.append({
                    "time": t_str,
                    "timestamp": t_val,
                    "type": "process_explosion",
                    "detail": f"Process count jumped: {int(round(proc_prev[i]))} → {int(round(proc_vals[i]))}",
                    "severity": "high",
                })

        # 5. Zombie buildup (dynamic BLACKBOX_ZOMBIE_LIMIT + sustained ratio)
        zombie_vals = np.where(np.isnan(raw_zombie), 0.0, raw_zombie)
        zombie_cond = zombie_vals > zombie_limit
        zombie_cond[0] = False
        zombie_sust = _sustained_mask(zombie_cond, ts, sustained_sec, sustained_ratio)
        if np.any(zombie_sust):
            for idx in np.flatnonzero(zombie_sust):
                i = int(idx)
                t_val, t_str = _fmt_time(i)
                events.append({
                    "time": t_str,
                    "timestamp": t_val,
                    "type": "zombie_buildup",
                    "detail": f"{int(round(zombie_vals[i]))} zombie processes detected",
                    "severity": "medium",
                })

        # 6. Disk I/O storm (vectorized Z-score with 0.5 floor + sustained ratio)
        disk_cond = disk_z > z_threshold
        disk_cond[0] = False
        disk_sust = _sustained_mask(disk_cond, ts, sustained_sec, sustained_ratio)
        if np.any(disk_sust):
            for idx in np.flatnonzero(disk_sust):
                i = int(idx)
                t_val, t_str = _fmt_time(i)
                events.append({
                    "time": t_str,
                    "timestamp": t_val,
                    "type": "io_storm",
                    "detail": f"Disk read spike: {float(disk_vals[i]):.1f} MB/s (baseline {disk_mean:.1f} MB/s)",
                    "severity": "high",
                })

        # 7. Swap spike (vectorized Z-score with 0.2 floor + BLACKBOX_SWAP_CRITICAL + sustained ratio)
        swap_cond = (swap_z > z_threshold) | (swap_vals >= swap_critical)
        swap_cond[0] = False
        swap_sust = _sustained_mask(swap_cond, ts, sustained_sec, sustained_ratio)
        if np.any(swap_sust):
            swap_prev = _pre_run_values(swap_cond, swap_vals)
            for idx in np.flatnonzero(swap_sust):
                i = int(idx)
                t_val, t_str = _fmt_time(i)
                c_swap = float(swap_vals[i])
                p_swap = float(swap_prev[i])
                events.append({
                    "time": t_str,
                    "timestamp": t_val,
                    "type": "swap_spike",
                    "detail": f"Swap jumped: {p_swap:.0f}% → {c_swap:.0f}%",
                    "severity": "high" if c_swap >= swap_critical else "medium",
                })

        # 8. Thermal spike (dynamic BLACKBOX_TEMP_CRITICAL + sustained ratio)
        if np.any(~np.isnan(raw_temp)):
            temp_vals = np.where(np.isnan(raw_temp), 0.0, raw_temp)
            temp_cond = (~np.isnan(raw_temp)) & (temp_vals >= temp_critical)
            temp_cond[0] = False
            temp_sust = _sustained_mask(temp_cond, ts, sustained_sec, sustained_ratio)
            if np.any(temp_sust):
                for idx in np.flatnonzero(temp_sust):
                    i = int(idx)
                    t_val, t_str = _fmt_time(i)
                    events.append({
                        "time": t_str,
                        "timestamp": t_val,
                        "type": "thermal_spike",
                        "detail": f"Thermal critical: {float(temp_vals[i]):.1f}°C (limit {temp_critical:.0f}°C)",
                        "severity": "high",
                    })

        if len(events) > 1:
            events.sort(key=lambda e: e.get("timestamp", 0))

    chain = _build_chain(events, min_gap_sec=max(1.0, sustained_sec))

    # Vectorized trend summary from extracted arrays
    trend_summary = (
        f"CPU: {_array_trend(raw_cpu)} | "
        f"Memory: {_array_trend(raw_mem)} | "
        f"Swap: {_array_trend(raw_swap)} | "
        f"Load avg: {rows[-1].get('load_avg1', 'N/A')}"
    )

    return {
        "total_rows": n,
        "cpu_baseline": round(cpu_mean, 1),
        "cpu_std": cpu_std,
        "mem_baseline": round(mem_mean, 1),
        "mem_std": mem_std,
        "disk_baseline": round(disk_mean, 1),
        "disk_std": disk_std,
        "swap_baseline": round(swap_mean, 1),
        "swap_std": swap_std,
        "series_raw_ts": series_raw_ts,
        "raw_cpu": series_raw_cpu,
        "raw_mem": series_raw_mem,
        "z_scores": series_cpu_z,
        "mem_z_scores": series_mem_z,
        "max_z": max_z,
        "events": events,
        "chain": chain,
        "timeline_text": _format_chain(chain),
        "trend_summary": trend_summary,
    }


def _build_events(rows: list[dict]) -> list[dict]:
    """Vectorized anomaly detection over `rows` using dynamic config thresholds and variance floors."""
    if len(rows) < 10:
        return []
    return analyze_window_numpy(rows)["events"]


def _build_chain(events: list[dict], min_gap_sec: float = 30.0) -> list[dict]:
    # Deduplicate events — same type can't repeat within min_gap_sec
    if not events:
        return []
    chain = []
    last_seen = {}
    for e in sorted(events, key=lambda x: x.get("timestamp", 0)):
        key = e["type"]
        ts = e.get("timestamp", 0)
        if key not in last_seen or ts - last_seen[key] >= min_gap_sec:
            chain.append(e)
            last_seen[key] = ts
    return chain


def _format_chain(chain: list[dict], max_events: int = 25) -> str:
    if not chain:
        return "No significant events detected in this window."
    # prioritize by severity, then keep chronological order among kept ones
    if len(chain) > max_events:
        high = [e for e in chain if e.get("severity") == "high"]
        rest = [e for e in chain if e.get("severity") != "high"]
        kept = (high + rest)[:max_events]
        chain = sorted(kept, key=lambda x: x.get("timestamp", 0))
    lines = []
    for i, e in enumerate(chain):
        arrow = "\n      ↓\n" if i < len(chain) - 1 else ""
        lines.append(f"[{e['time']}] {e['detail']}{arrow}")
    if len(chain) == max_events:
        lines.append(f"\n...(chain truncated to {max_events} most significant events)")
    return "\n".join(lines)


def _trend_summary(rows: list[dict]) -> str:
    # Summarize metric trends over the window for LLM context
    if not rows:
        return "No data."
    return analyze_window_numpy(rows)["trend_summary"]


def get_last_replay_analytics(crash_time: float, window_minutes: int) -> dict | None:
    """Returns cached NumPy analytics from the most recent `replay()` call on this thread if matching."""
    cached = getattr(_replay_tls, "last_analytics", None)
    if cached is not None:
        c_time, c_win, analytics = cached
        if c_win == window_minutes and abs(c_time - crash_time) < 1e-6:
            return analytics
    return None


def replay(conn, crash_time: float = None, window_minutes: int = 30) -> dict:
    if crash_time is None:
        crash_time = time.time()
    start_time = crash_time - (window_minutes * 60)
    rows = get_window_rows(conn, start_time, crash_time)

    analytics = analyze_window_numpy(rows)
    _replay_tls.last_analytics = (crash_time, window_minutes, analytics)

    return {
        "crash_time": crash_time,
        "window_start": start_time,
        "total_rows": analytics["total_rows"],
        "events": analytics["events"],
        "chain": analytics["chain"],
        "timeline_text": analytics["timeline_text"],
        "trend_summary": analytics["trend_summary"],
    }


def build_llm_context(
    conn,
    crash_time: float = None,
    heartbeat_gap: float = None,
    systemd_crash: bool = None,
    replay_result: dict = None,
) -> str:
    # Builds rich context string to feed to LLaMA. Includes trend, event chain, crash signal info
    result = replay_result if replay_result is not None else replay(conn, crash_time=crash_time)

    # crash signal section
    crash_signal = ""
    if heartbeat_gap is not None:
        crash_signal += f"Heartbeat gap: {heartbeat_gap:.1f}s (daemon stopped unexpectedly). "
    if systemd_crash is not None:
        crash_signal += f"Systemd journal: {'crash detected' if systemd_crash else 'clean shutdown'}."

    window_min = 30
    if "crash_time" in result and "window_start" in result:
        try:
            window_min = max(1, int(round((float(result["crash_time"]) - float(result["window_start"])) / 60.0)))
        except Exception:
            window_min = 30

    context = f"""=== CogniOS BlackBox Crash Report ===

Window: last {window_min} minutes | Total telemetry rows: {result['total_rows']}

--- Metric Trends ---
{result['trend_summary']}

--- Event Chain (what happened, in order) ---
{result['timeline_text']}

--- Crash Signal ---
{crash_signal if crash_signal else 'No crash signal info available.'}
"""
    return context
