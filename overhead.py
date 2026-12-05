"""Resource and latency profiler for OS Doctor runtime inference."""
import cProfile
import io
import os
import pstats
import threading
import time
import warnings

import pandas as pd
import psutil

from os_doctor.featuring import ML_FEATURES
from os_doctor.i_forest_predict import (
    RollingIQRCalibrator,
    evaluate_anomaly_tick,
    load_available_models,
)
from os_doctor.os_doctor_db import generate_linux_workload_dataframe


class ResourceProfiler:
    def __init__(self, interval=0.1):
        self.interval = interval
        self.process = psutil.Process(os.getpid())
        self.stop_signal = threading.Event()

        # Data tracking arrays
        self.cpu_samples = []
        self.ram_samples = []

    def _sample_loop(self):
        """Background sampling loop for resource spikes."""
        # Initialize first CPU calculation benchmark
        self.process.cpu_percent(interval=None)

        while not self.stop_signal.is_set():
            try:
                # Capture physical memory allocated to RAM (RSS) in Megabytes
                mem_mb = self.process.memory_info().rss / (1024 ** 2)
                self.ram_samples.append(mem_mb)

                # Capture system-adjusted CPU utilization percentage
                cpu_p = self.process.cpu_percent(interval=None)
                self.cpu_samples.append(cpu_p)

                time.sleep(self.interval)
            except (psutil.NoSuchProcess, psutil.AccessDenied):
                break

    def run_profile(self, target_function, *args, **kwargs):
        # Establish baseline metrics
        self.stop_signal.clear()
        self.cpu_samples = []
        self.ram_samples = []
        initial_ram = self.process.memory_info().rss / (1024 ** 2)

        # Launch sampling worker thread
        sampler_thread = threading.Thread(target=self._sample_loop, daemon=True)
        sampler_thread.start()

        start_time = time.perf_counter()
        result = None

        # Execute your application and safely intercept Ctrl+C closure
        try:
            result = target_function(*args, **kwargs)
        except KeyboardInterrupt:
            print("\n[!] Profiling stopped manually via Ctrl+C. Generating report...")
        finally:
            # Terminate sampling once execution completes or is interrupted
            end_time = time.perf_counter()
            self.stop_signal.set()
            sampler_thread.join()

        # Compile statistics
        duration = end_time - start_time
        peak_ram = max(self.ram_samples) if self.ram_samples else initial_ram
        ram_overhead = peak_ram - initial_ram
        avg_cpu = sum(self.cpu_samples) / len(self.cpu_samples) if self.cpu_samples else 0.0
        peak_cpu = max(self.cpu_samples) if self.cpu_samples else 0.0

        # Output Results
        print("=" * 45)
        print("           RESOURCE OVERHEAD REPORT          ")
        print("=" * 45)
        print(f"Total Execution Time : {duration:.4f} seconds")
        print("-" * 45)
        print(f"Baseline RAM Usage   : {initial_ram:.2f} MB")
        print(f"Peak RAM Usage       : {peak_ram:.2f} MB")
        print(f"Net RAM Overhead     : +{ram_overhead:.2f} MB (Delta)")
        print("-" * 45)
        print(f"Average CPU Load     : {avg_cpu:.1f}%")
        print(f"Peak CPU Spike       : {peak_cpu:.1f}%")
        print("=" * 45)

        return {
            "duration_sec": duration,
            "initial_ram_mb": initial_ram,
            "peak_ram_mb": peak_ram,
            "ram_overhead_mb": ram_overhead,
            "avg_cpu_pct": avg_cpu,
            "peak_cpu_pct": peak_cpu,
            "result": result,
        }


def run_osd(num_ticks: int = 40) -> dict:
    """
    Profile OS Doctor startup warning count and per-tick inference latency
    across all four workloads (idle, browsing, coding, gaming).
    """
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("default")
        t_load_start = time.perf_counter()
        models = load_available_models()
        startup_ms = (time.perf_counter() - t_load_start) * 1000.0

    sklearn_warnings = [
        str(w.message)
        for w in caught
        if "sklearn" in str(w.filename).lower()
        or "InconsistentVersionWarning" in type(w.message).__name__
    ]

    calibrator = RollingIQRCalibrator()
    sample_frames = {}
    for wid in sorted(models):
        df, ts = generate_linux_workload_dataframe(wid, n_rows=256, seed=100 + wid)
        sample_frames[wid] = (df, ts)

    tick_latencies_ms = []
    metadata = {"timestamp": "2026-12-05T00:00:00+00:00", "cpu_1_name": "python3", "cpu_1_pid": 1001}

    wids = sorted(models)
    for i in range(num_ticks):
        wid = wids[i % len(wids)]
        df_pool, ts_pool = sample_frames[wid]
        row_df = df_pool.iloc[[i % len(df_pool)]][ML_FEATURES]
        metadata["timestamp"] = ts_pool[i % len(ts_pool)]

        t0 = time.perf_counter()
        evaluate_anomaly_tick(
            raw_df=row_df,
            metadata=metadata,
            workload_id=wid,
            focusos_confidence=0.90,
            models=models,
            calibrator=calibrator,
            persist_alert=False,
        )
        tick_latencies_ms.append((time.perf_counter() - t0) * 1000.0)

    mean_ms = sum(tick_latencies_ms) / len(tick_latencies_ms) if tick_latencies_ms else 0.0
    max_ms = max(tick_latencies_ms) if tick_latencies_ms else 0.0
    sorted_ms = sorted(tick_latencies_ms)
    p95_ms = sorted_ms[int(0.95 * (len(sorted_ms) - 1))] if sorted_ms else 0.0

    summary = {
        "models_loaded": len(models),
        "startup_ms": round(startup_ms, 3),
        "sklearn_warning_count": len(sklearn_warnings),
        "sklearn_warnings": sklearn_warnings,
        "ticks": num_ticks,
        "mean_tick_ms": round(mean_ms, 3),
        "p95_tick_ms": round(p95_ms, 3),
        "max_tick_ms": round(max_ms, 3),
    }
    print(
        f"[overhead] Models loaded: {summary['models_loaded']} | "
        f"Startup: {summary['startup_ms']:.2f} ms | "
        f"sklearn warnings: {summary['sklearn_warning_count']} | "
        f"Tick latency mean={summary['mean_tick_ms']:.2f} ms, "
        f"p95={summary['p95_tick_ms']:.2f} ms, max={summary['max_tick_ms']:.2f} ms"
    )
    return summary


def calculate_overhead(num_ticks: int = 40) -> dict:
    pr = cProfile.Profile()
    pr.enable()

    summary = run_osd(num_ticks=num_ticks)

    pr.disable()
    s = io.StringIO()
    sortby = "cumulative"
    ps = pstats.Stats(pr, stream=s).sort_stats(sortby)
    ps.print_stats(20)
    print(s.getvalue())
    return summary


def profile_focusos_hotspots(iterations: int = 50, sqlite_rows: int = 50_000) -> dict:
    """
    cProfile & latency benchmark gating the Rust PyO3 FocusOS kernel against
    pure-Python reference implementations across:
      1. 30-row sliding-window 22-feature extraction
      2. 40-process vocabulary RegexSet matching
      3. Window fetch + feature extraction + 40-process matching on a 50k-row SQLite DB
    """
    from datetime import datetime, timedelta, timezone
    import json
    import sqlite3
    import tempfile

    import db
    from focusos.feature_engineer import (
        extract_features,
        extract_features_from_db,
        extract_features_py,
    )
    from focusos.kernel import force_python_fallback, is_rust_kernel_active
    from focusos.rules.process_vocab import (
        match_process_to_bucket_uncompiled_py,
        match_processes_batch,
    )
    from focusos.sliding_window import close_cached_read_connections, get_window_from_db

    sample_procs_40 = [
        "gcc", "cc1plus", "clang++", "rustc", "cargo", "make", "ninja", "cmake",
        "code", "pycharm", "nvim", "rust-analyzer", "node", "git", "bash", "tmux",
        "google-chrome-stable", "firefox", "brave", "vivaldi",
        "zoom", "discord", "teams", "slack",
        "steam", "csgo", "lutris", "proton",
        "ffmpeg", "blender", "handbrake", "obs",
        "systemd", "kworker/0:1", "pipewire", "dbus-daemon",
        "spotify", "unknown_worker_1", "backup_agent", "custom_daemon",
    ]

    base_ts = datetime.now(timezone.utc) - timedelta(seconds=sqlite_rows)
    proc_json = json.dumps([["gcc", 42.5, 4.1], ["code", 12.0, 6.2], ["chrome", 5.1, 8.0]])

    with tempfile.TemporaryDirectory() as tmpdir:
        bench_db = os.path.join(tmpdir, "bench_50k.db")
        conn = db.create_connection(bench_db)
        rows = []
        for i in range(sqlite_rows):
            ts = (base_ts + timedelta(seconds=i)).isoformat()
            rows.append((
                ts,
                35.0 + (i % 15),
                3200.0,
                100.0 + i * 0.6,
                20.0 + i * 0.1,
                500.0 + i * 0.3,
                2.0,
                120.0 + i * 0.7,
                10000 + i * 420,
                48.0 + (i % 5) * 0.2,
                8 * 1024 * 1024 * 1024,
                8 * 1024 * 1024 * 1024,
                2 * 1024 * 1024 * 1024,
                512 * 1024 * 1024,
                4.0,
                0,
                0,
                50.0,
                2.4,
                4.1,
                100 + i,
                200 + i,
                0.35 + (i % 4) * 0.05,
                1024 * 1024 + i * 180000,
                2 * 1024 * 1024 + i * 240000,
                100 + i * 10,
                150 + i * 12,
                0,
                0,
                1.8,
                1.5,
                1.2,
                445,
                4,
                440,
                0,
                54.0,
                60.0,
                92.0,
                proc_json,
                1180,
                0.25,
                250.0,
                0,
                0.5,
                6.2,
                0.8,
                0.2,
                3.4,
                0.5,
                0.0,
                0.0,
                0.0,
                1.2,
                1800,
                0.0,
                0.1,
                0.14,
            ))

        cols = [
            "timestamp", "cpu_usage_percent", "cpu_freq", "cpu_user_time", "cpu_system_time",
            "cpu_idle_time", "cpu_iowait_time", "cpu_busy_time", "cpu_ctx_switches",
            "memory_percent", "memory_used", "memory_available", "memory_cached", "memory_buffers",
            "swap_percent", "swap_sin", "swap_sout", "disk_usage_percent", "disk_read_mb_s",
            "disk_write_mb_s", "disk_read_time", "disk_write_time", "net_rate_mb_s",
            "net_bytes_sent", "net_bytes_recv", "net_packets_sent", "net_packets_recv",
            "net_errs", "net_drops", "load_avg_1", "load_avg_5", "load_avg_15",
            "total_processes", "running_processes", "sleeping_processes", "zombie_processes",
            "avg_temp", "max_temp", "battery_percent", "process_data", "num_threads",
            "nr_running_per_core", "involuntary_context_switch_rate", "uninterruptible_d_state_count",
            "cpu_iowait_percent", "cpu_psi_some_avg10", "memory_psi_some_avg10",
            "memory_psi_full_avg10", "io_psi_some_avg10", "io_psi_full_avg10",
            "direct_reclaim_rate", "major_page_fault_rate", "swap_out_rate", "io_latency",
            "system_open_fds", "thermal_throttling_events", "tcp_retrans_rate", "udp_tcp_ratio",
        ]
        placeholders = ", ".join("?" for _ in cols)
        conn.executemany(
            f"INSERT INTO layer1_sys ({', '.join(cols)}) VALUES ({placeholders})",
            rows,
        )
        conn.commit()
        conn.close()

        window_df = get_window_from_db(db_path=bench_db, limit=30)

        # 1. cProfile pure-Python uncompiled regex + pure-Python feature extraction baseline
        pr = cProfile.Profile()
        pr.enable()
        t_py0 = time.perf_counter()
        with force_python_fallback():
            for _ in range(iterations):
                extract_features_py(window_df, cpu_cores=8)
                for pname in sample_procs_40:
                    match_process_to_bucket_uncompiled_py(pname)
        py_combined_ms = ((time.perf_counter() - t_py0) * 1000.0) / max(1, iterations)
        pr.disable()

        prof_stream = io.StringIO()
        pstats.Stats(pr, stream=prof_stream).sort_stats("cumulative").print_stats(12)

        # Warmup Rust kernel and SQLite cache
        extract_features(window_df, cpu_cores=8)
        extract_features_from_db(db_path=bench_db, limit=30, cpu_cores=8)
        match_processes_batch(sample_procs_40)

        # 2. Rust PyO3 30-row feature extraction + 40-process RegexSet matching
        t_rs_feat = time.perf_counter()
        for _ in range(iterations):
            extract_features(window_df, cpu_cores=8)
        rust_feature_ms = ((time.perf_counter() - t_rs_feat) * 1000.0) / max(1, iterations)

        t_rs_vocab = time.perf_counter()
        for _ in range(iterations):
            match_processes_batch(sample_procs_40)
        rust_vocab_ms = ((time.perf_counter() - t_rs_vocab) * 1000.0) / max(1, iterations)

        rust_combined_ms = rust_feature_ms + rust_vocab_ms

        # 3. 50k-row SQLite indexed window fetch + feature extraction + 40-process vocab
        t_db = time.perf_counter()
        for _ in range(iterations):
            extract_features_from_db(db_path=bench_db, limit=30, cpu_cores=8)
            match_processes_batch(sample_procs_40)
        sqlite_50k_end_to_end_ms = ((time.perf_counter() - t_db) * 1000.0) / max(1, iterations)
        close_cached_read_connections()

    report = {
        "rust_kernel_active": is_rust_kernel_active(),
        "sqlite_rows": sqlite_rows,
        "iterations": iterations,
        "python_baseline_combined_ms": round(py_combined_ms, 4),
        "rust_feature_30row_ms": round(rust_feature_ms, 4),
        "rust_vocab_40proc_ms": round(rust_vocab_ms, 4),
        "rust_combined_ms": round(rust_combined_ms, 4),
        "sqlite_50k_end_to_end_ms": round(sqlite_50k_end_to_end_ms, 4),
        "speedup_x": round(py_combined_ms / max(rust_combined_ms, 1e-6), 2),
        "cprofile_top": prof_stream.getvalue(),
    }
    print(
        f"[focusos-overhead] rust_active={report['rust_kernel_active']} | "
        f"py_baseline={report['python_baseline_combined_ms']:.3f} ms -> "
        f"rust_combined={report['rust_combined_ms']:.3f} ms "
        f"(feat={report['rust_feature_30row_ms']:.3f} ms, vocab={report['rust_vocab_40proc_ms']:.3f} ms, "
        f"{report['speedup_x']:.1f}x speedup) | "
        f"50k-SQLite e2e={report['sqlite_50k_end_to_end_ms']:.3f} ms"
    )
    return report


if __name__ == "__main__":
    profiler = ResourceProfiler(interval=0.02)
    profiler.run_profile(calculate_overhead, 40)
    profile_focusos_hotspots(iterations=50, sqlite_rows=50_000)
