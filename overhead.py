"""Unified resource and latency benchmark for OS Doctor, FocusOS, and BlackBox."""
import argparse
import cProfile
from datetime import datetime, timedelta, timezone
import io
import json
import os
import pstats
import tempfile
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


def _populate_benchmark_sqlite_db(db_path: str, total_sys_rows: int = 2_000, n_proc_rows: int = 30) -> None:
    """Create a realistic SQLite WAL benchmark DB with layer1_sys + layer2_proc telemetry."""
    from datetime import datetime, timedelta, timezone
    import json
    import db

    conn = db.create_connection(db_path)
    db.init_layer2_db(conn)
    now_dt = datetime.now(timezone.utc)
    proc_json = json.dumps([
        ["code", 18.5, 5.2],
        ["google-chrome", 9.4, 7.1],
        ["gcc", 42.0, 3.8],
    ])

    active_rows = min(max(total_sys_rows, 130), 200)
    archive_rows = max(0, total_sys_rows - active_rows)
    if archive_rows > 0:
        archive_ts = (now_dt - timedelta(days=7)).isoformat(timespec="microseconds")
        conn.execute(
            """
            WITH RECURSIVE cnt(x) AS (
                SELECT 1 UNION ALL SELECT x + 1 FROM cnt WHERE x < ?
            )
            INSERT INTO layer1_sys (
                timestamp, cpu_usage_percent, cpu_freq, cpu_user_time, cpu_system_time,
                cpu_idle_time, cpu_iowait_time, cpu_busy_time, cpu_ctx_switches,
                memory_percent, memory_used, memory_available, memory_cached, memory_buffers,
                swap_percent, swap_sin, swap_sout, disk_usage_percent, disk_read_mb_s,
                disk_write_mb_s, disk_read_time, disk_write_time, net_rate_mb_s,
                net_bytes_sent, net_bytes_recv, net_packets_sent, net_packets_recv,
                net_errs, net_drops, load_avg_1, load_avg_5, load_avg_15,
                total_processes, running_processes, sleeping_processes, zombie_processes,
                avg_temp, max_temp, battery_percent, process_data, num_threads,
                nr_running_per_core, involuntary_context_switch_rate,
                uninterruptible_d_state_count, cpu_iowait_percent, cpu_psi_some_avg10,
                memory_psi_some_avg10, memory_psi_full_avg10, io_psi_some_avg10,
                io_psi_full_avg10, direct_reclaim_rate, major_page_fault_rate,
                swap_out_rate, io_latency, system_open_fds, thermal_throttling_events,
                tcp_retrans_rate, udp_tcp_ratio
            )
            SELECT
                ?, 26.0, 2900.0, 200.0, 40.0, 600.0, 0.5, 240.0, 12000.0,
                46.0, 8589934592, 8589934592, 2147483648, 536870912,
                2.0, 0, 0, 48.0, 1.2, 1.8, 100, 150, 0.4,
                1048576, 2097152, 200, 300, 0, 0, 1.4, 1.2, 1.0,
                320, 3, 317, 0, 52.0, 58.0, 90.0, ?, 980,
                0.35, 320.0, 0, 0.5, 2.5, 0.4, 0.0, 1.1, 0.0,
                0.0, 0.2, 0.0, 1.1, 1400, 0.0, 0.05, 0.12
            FROM cnt
            """,
            (archive_rows, archive_ts, proc_json),
        )

    fresh_rows = []
    for i in range(active_rows):
        ts = (now_dt - timedelta(seconds=(active_rows - 1 - i))).isoformat(timespec="microseconds")
        fresh_rows.append((
            ts,
            24.0 + (i % 8) * 1.5,
            2900.0 + (i % 5) * 20.0,
            200.0 + i * 0.65,
            40.0 + i * 0.12,
            600.0 + i * 0.8,
            0.5,
            240.0 + i * 0.77,
            12000.0 + i * 380.0,
            46.0 + (i % 4) * 0.2,
            8589934592,
            8589934592,
            2147483648,
            536870912,
            2.0,
            0,
            0,
            48.0,
            1.2,
            1.8,
            100 + i,
            150 + i,
            0.4 + (i % 3) * 0.05,
            1048576 + i * 163840,
            2097152 + i * 262144,
            200 + i * 10,
            300 + i * 14,
            0,
            0,
            1.4,
            1.2,
            1.0,
            320,
            3,
            317,
            0,
            52.0,
            58.0,
            90.0,
            proc_json,
            980 + (i % 4),
            0.35,
            320.0,
            0,
            0.5,
            2.5,
            0.4,
            0.0,
            1.1,
            0.0,
            0.0,
            0.2,
            0.0,
            1.1,
            1400 + (i % 3),
            0.0,
            0.05,
            0.12,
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
        fresh_rows,
    )

    now_ep = time.time()
    proc_rows = []
    for j in range(max(n_proc_rows, 26)):
        proc_rows.append((
            now_ep - (max(n_proc_rows, 26) - 1 - j) * 5.0,
            1001, 1, "code", "running", 18.5,
            1002, 1, "google-chrome", "sleeping", 9.4,
            1003, 1, "gcc", "running", 42.0,
            0, 0, "", "", None,
            0, 0, "", "", None,
            1001, 1, "code", "running", 620.0, 84.0,
            1002, 1, "google-chrome", "sleeping", 940.0, 140.0,
            1003, 1, "gcc", "running", 310.0, 32.0,
            0, 0, "", "", None, None,
            0, 0, "", "", None, None,
        ))
    conn.executemany(
        f"INSERT INTO layer2_proc VALUES (NULL, {', '.join('?' for _ in range(56))})",
        proc_rows,
    )
    conn.commit()
    conn.close()


def run_osd(num_ticks: int = 40, sqlite_rows: int = 2_000) -> dict:
    """
    Profile end-to-end SQLite window reads, FocusOS workload classification,
    and OS Doctor SQLite payload extraction + anomaly scoring latency across
    all four workloads (idle, browsing, coding, gaming).
    """
    import tempfile
    from focusos.feature_engineer import extract_features_from_db
    from focusos.models.classifier import WorkloadPredictor, get_predictor
    from focusos.sliding_window import close_cached_read_connections, get_window_from_db
    from os_doctor.featuring import (
        close_cached_os_doctor_connections,
        get_inference_payload_predict,
    )

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("default")
        t_load_start = time.perf_counter()
        models = load_available_models()
        predictor: WorkloadPredictor = get_predictor()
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

    window_read_ms_list = []
    focusos_classify_ms_list = []
    osd_payload_ms_list = []
    tick_latencies_ms = []
    combined_cycle_ms_list = []

    wids = sorted(models)
    with tempfile.TemporaryDirectory() as tmpdir:
        bench_db = os.path.join(tmpdir, "osd_profile.db")
        _populate_benchmark_sqlite_db(bench_db, total_sys_rows=sqlite_rows)

        # Warm up SQLite connection caches and predictor once before timed loop
        get_window_from_db(db_path=bench_db, limit=30)
        warm_feats, _ = extract_features_from_db(db_path=bench_db, limit=30)
        if warm_feats is not None:
            predictor.predict(warm_feats)
        get_inference_payload_predict(bench_db)

        for i in range(num_ticks):
            wid = wids[i % len(wids)]

            # 1. SQLite sliding-window DataFrame read (focusos/sliding_window.py)
            t_win0 = time.perf_counter()
            get_window_from_db(db_path=bench_db, limit=30)
            win_ms = (time.perf_counter() - t_win0) * 1000.0
            window_read_ms_list.append(win_ms)

            # 2. Live FocusOS SQLite feature engineering + XGBoost Booster.inplace_predict
            t_fo0 = time.perf_counter()
            feats_df, _ = extract_features_from_db(db_path=bench_db, limit=30)
            fo_pred = predictor.predict(feats_df)
            fo_ms = (time.perf_counter() - t_fo0) * 1000.0
            focusos_classify_ms_list.append(fo_ms)
            fo_conf = round(float(fo_pred["confidence"]) / 100.0, 4) if fo_pred else 0.90

            # 3. OS Doctor SQLite payload extraction + IsolationForest/guardrail tick
            t_osd0 = time.perf_counter()
            raw_df, _, metadata = get_inference_payload_predict(bench_db)
            t_payload_end = time.perf_counter()
            payload_ms = (t_payload_end - t_osd0) * 1000.0
            osd_payload_ms_list.append(payload_ms)

            if raw_df is not None and not raw_df.empty:
                scoring_df = raw_df
                scoring_meta = metadata
            else:
                df_pool, ts_pool = sample_frames[wid]
                scoring_df = df_pool.iloc[[i % len(df_pool)]][ML_FEATURES]
                scoring_meta = {"timestamp": ts_pool[i % len(ts_pool)]}
            evaluate_anomaly_tick(
                raw_df=scoring_df,
                metadata=scoring_meta,
                workload_id=wid,
                focusos_confidence=fo_conf,
                models=models,
                calibrator=calibrator,
                persist_alert=False,
            )
            osd_tick_ms = (time.perf_counter() - t_osd0) * 1000.0
            tick_latencies_ms.append(osd_tick_ms)
            combined_cycle_ms_list.append(fo_ms + osd_tick_ms)

        close_cached_read_connections()
        close_cached_os_doctor_connections()

    def _mean(vals: list[float]) -> float:
        return (sum(vals) / len(vals)) if vals else 0.0

    mean_ms = _mean(tick_latencies_ms)
    max_ms = max(tick_latencies_ms) if tick_latencies_ms else 0.0
    sorted_ms = sorted(tick_latencies_ms)
    p95_ms = sorted_ms[int(0.95 * (len(sorted_ms) - 1))] if sorted_ms else 0.0

    mean_win_ms = _mean(window_read_ms_list)
    mean_fo_ms = _mean(focusos_classify_ms_list)
    mean_payload_ms = _mean(osd_payload_ms_list)
    mean_combined_ms = _mean(combined_cycle_ms_list)
    sorted_comb = sorted(combined_cycle_ms_list)
    p95_combined_ms = sorted_comb[int(0.95 * (len(sorted_comb) - 1))] if sorted_comb else 0.0

    summary = {
        "models_loaded": len(models),
        "startup_ms": round(startup_ms, 3),
        "sklearn_warning_count": len(sklearn_warnings),
        "sklearn_warnings": sklearn_warnings,
        "sqlite_rows": sqlite_rows,
        "ticks": num_ticks,
        "mean_window_read_ms": round(mean_win_ms, 3),
        "mean_focusos_classify_ms": round(mean_fo_ms, 3),
        "mean_osd_payload_ms": round(mean_payload_ms, 3),
        "mean_tick_ms": round(mean_ms, 3),
        "p95_tick_ms": round(p95_ms, 3),
        "max_tick_ms": round(max_ms, 3),
        "mean_combined_inference_ms": round(mean_combined_ms, 3),
        "p95_combined_inference_ms": round(p95_combined_ms, 3),
    }
    print(
        f"[overhead] Models loaded: {summary['models_loaded']} | "
        f"Startup: {summary['startup_ms']:.2f} ms | "
        f"sklearn warnings: {summary['sklearn_warning_count']} | "
        f"SQLite window={summary['mean_window_read_ms']:.2f} ms | "
        f"FocusOS={summary['mean_focusos_classify_ms']:.2f} ms | "
        f"OS Doctor tick mean={summary['mean_tick_ms']:.2f} ms "
        f"(payload={summary['mean_osd_payload_ms']:.2f} ms, p95={summary['p95_tick_ms']:.2f} ms) | "
        f"Combined={summary['mean_combined_inference_ms']:.2f} ms"
    )
    return summary


def calculate_overhead(num_ticks: int = 40, sqlite_rows: int = 2_000) -> dict:
    # 1. Measure accurate wall-clock latency without cProfile tracing overhead
    summary = run_osd(num_ticks=num_ticks, sqlite_rows=sqlite_rows)

    # 2. Collect cProfile call-graph statistics on a lightweight sample pass
    pr = cProfile.Profile()
    pr.enable()
    with io.StringIO() as quiet_buf:
        import contextlib
        with contextlib.redirect_stdout(quiet_buf):
            run_osd(num_ticks=max(8, num_ticks // 4), sqlite_rows=min(sqlite_rows, 2_000))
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


def run_focusos(num_ticks: int = 40) -> dict:
    """
    Profile FocusOS startup warning count and per-tick live inference + hybrid
    rule-engine latency against an isolated temporary SQLite telemetry database.
    """
    import db
    from focusos.models.classifier import (
        WorkloadPredictor,
        predict_live_workload,
        reset_predictor,
    )
    from focusos.rules.rule_engine import evaluate
    from focusos.sliding_window import close_cached_read_connections
    from cognios_as_daemon import FocusWindowRingBuffer

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        reset_predictor()
        t_load_start = time.perf_counter()
        predictor = WorkloadPredictor()
        startup_ms = (time.perf_counter() - t_load_start) * 1000.0

    warning_messages = [str(w.message) for w in caught]

    sample_procs = [
        {"pid": 2001, "name": "rustc", "cpu_percent": 38.0, "memory_rss_mb": 420.0},
        {"pid": 2002, "name": "code", "cpu_percent": 14.0, "memory_rss_mb": 650.0},
        {"pid": 2003, "name": "firefox", "cpu_percent": 6.5, "memory_rss_mb": 520.0},
        {"pid": 2004, "name": "bash", "cpu_percent": 0.4, "memory_rss_mb": 12.0},
    ]
    sys_metrics = {"cpu_usage_percent": 58.0, "memory_used": 6144.0, "core_count": 8}

    tick_latencies_ms: list[float] = []
    ring_snapshot_latencies_ms: list[float] = []
    ring = FocusWindowRingBuffer()
    base_ts = datetime.now(timezone.utc) - timedelta(seconds=120)
    proc_json = json.dumps([["rustc", 38.0, 5.1], ["code", 14.0, 8.0], ["firefox", 6.5, 6.4]])

    with tempfile.TemporaryDirectory() as tmpdir:
        foc_db = os.path.join(tmpdir, "focusos_bench.db")
        conn = db.create_connection(foc_db)
        try:
            for i in range(60):
                ts = (base_ts + timedelta(seconds=i * 2)).isoformat()
                ring.append_layer1({
                    "timestamp": ts,
                    "cpu_usage_percent": 42.0 + (i % 10),
                    "memory_percent": 48.0 + i * 0.05,
                    "swap_percent": 2.0,
                    "net_bytes_sent": 1_000_000 + i * 120_000,
                    "net_bytes_received": 2_000_000 + i * 240_000,
                    "net_rate_mb_s": 0.45,
                    "udp_tcp_ratio": 0.12,
                    "disk_read": 3.2,
                    "disk_write": 4.8,
                    "total_processes": 380,
                    "num_threads": 1150,
                    "load_avg1": 2.1,
                    "cpu_ctx_switches": 50_000 + i * 1500,
                    "cpu_user_time": 200.0 + i * 1.4,
                    "cpu_system_time": 40.0 + i * 0.3,
                    "cpu_psi_some_avg10": 4.5,
                    "memory_psi_some_avg10": 0.6,
                    "memory_psi_full_avg10": 0.1,
                    "io_psi_some_avg10": 1.8,
                    "process_data": proc_json,
                })
                conn.execute(
                    """
                    INSERT INTO layer1_sys (
                        timestamp, cpu_usage_percent, memory_percent, swap_percent,
                        net_bytes_sent, net_bytes_recv, net_rate_mb_s, udp_tcp_ratio,
                        disk_read_mb_s, disk_write_mb_s, total_processes, num_threads,
                        load_avg_1, cpu_ctx_switches, cpu_user_time, cpu_system_time,
                        cpu_psi_some_avg10, memory_psi_some_avg10, memory_psi_full_avg10,
                        io_psi_some_avg10, process_data
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        ts,
                        42.0 + (i % 10),
                        48.0 + i * 0.05,
                        2.0,
                        1_000_000 + i * 120_000,
                        2_000_000 + i * 240_000,
                        0.45,
                        0.12,
                        3.2,
                        4.8,
                        380,
                        1150,
                        2.1,
                        50_000 + i * 1500,
                        200.0 + i * 1.4,
                        40.0 + i * 0.3,
                        4.5,
                        0.6,
                        0.1,
                        1.8,
                        proc_json,
                    ),
                )
            conn.commit()
        finally:
            conn.close()

        ref_now = (base_ts + timedelta(seconds=59 * 2)).isoformat()
        ring.layer1_frame(limit=30, min_rows=5)
        try:
            for _ in range(num_ticks):
                t0 = time.perf_counter()
                window = ring.layer1_frame(limit=30, min_rows=5)
                ring_snapshot_latencies_ms.append((time.perf_counter() - t0) * 1000.0)
                pred = predict_live_workload(window_df=window, now=ref_now)
                evaluate(sample_procs, sys_metrics)
                tick_latencies_ms.append((time.perf_counter() - t0) * 1000.0)
                if not pred.get("is_valid"):
                    raise RuntimeError(f"FocusOS benchmark tick failed: {pred}")
        finally:
            close_cached_read_connections()

    mean_ms = sum(tick_latencies_ms) / len(tick_latencies_ms) if tick_latencies_ms else 0.0
    max_ms = max(tick_latencies_ms) if tick_latencies_ms else 0.0
    sorted_ms = sorted(tick_latencies_ms)
    p95_ms = sorted_ms[int(0.95 * (len(sorted_ms) - 1))] if sorted_ms else 0.0
    ring_batches_ms = []
    for _ in range(5):
        ring_start = time.perf_counter()
        for _ in range(200):
            ring.layer1_frame(limit=30, min_rows=5)
        ring_batches_ms.append((time.perf_counter() - ring_start) * 1000.0 / 200.0)

    summary = {
        "subsystem": "focusos",
        "classes_loaded": len(predictor.label_encoder.classes_),
        "startup_ms": round(startup_ms, 3),
        "warning_count": len(warning_messages),
        "warnings": warning_messages,
        "ticks": num_ticks,
        "mean_tick_ms": round(mean_ms, 3),
        "p95_tick_ms": round(p95_ms, 3),
        "max_tick_ms": round(max_ms, 3),
        "ring_snapshot_ms": round(min(ring_batches_ms), 4),
    }
    print(
        f"[overhead:focusos] Classes: {summary['classes_loaded']} | "
        f"Startup: {summary['startup_ms']:.2f} ms | "
        f"warnings: {summary['warning_count']} | "
        f"Tick latency mean={summary['mean_tick_ms']:.2f} ms, "
        f"p95={summary['p95_tick_ms']:.2f} ms, max={summary['max_tick_ms']:.2f} ms | "
        f"ring snapshot={summary['ring_snapshot_ms']:.4f} ms"
    )
    return summary


def run_blackbox(num_ticks: int = 40) -> dict:
    """
    Profile BlackBox rolling SQLite telemetry writes and post-crash replay/context
    generation against an isolated temporary database.
    """
    from blackbox import recorder, replay

    orig_prune_time = recorder._last_prune_time
    tick_latencies_ms: list[float] = []
    replay_ms = 0.0
    base_epoch = time.time() - max(num_ticks, 20) * 5.0

    try:
        with tempfile.TemporaryDirectory() as tmpdir:
            bb_db = os.path.join(tmpdir, "blackbox_bench.db")
            conn = recorder.get_blackbox_conn(bb_db)
            try:
                recorder.create_blackbox_table(conn)
                for i in range(max(num_ticks, 1)):
                    row = {
                        "timestamp": base_epoch + i * 5.0,
                        "cpu_usage_percent": 22.0 + (70.0 if i == num_ticks - 1 else (i % 6)),
                        "cpu_ctx_switches": 1800.0 + i * 40.0,
                        "cpu_busy_time": 150.0 + i * 2.5,
                        "cpu_iowait_time": 0.6,
                        "memory_percent": 46.0 + i * 0.25,
                        "memory_used": 4_800_000_000,
                        "swap_percent": 4.0,
                        "disk_read": 2.4,
                        "disk_write": 1.6,
                        "net_rate_mb_s": 0.35,
                        "net_bytes_sent": 200_000 + i * 5000,
                        "net_bytes_received": 450_000 + i * 8000,
                        "total_processes": 280 + (35 if i == num_ticks - 1 else 0),
                        "running_processes": 3,
                        "zombie_processes": 0,
                        "load_avg1": 1.15,
                        "load_avg5": 0.95,
                        "avg_temp": 55.0,
                    }
                    t0 = time.perf_counter()
                    recorder.write_telemetry(conn, row)
                    tick_latencies_ms.append((time.perf_counter() - t0) * 1000.0)

                crash_ts = base_epoch + max(num_ticks - 1, 0) * 5.0
                t_rep = time.perf_counter()
                rep = replay.replay(conn, crash_time=crash_ts, window_minutes=30)
                replay.build_llm_context(conn, crash_time=crash_ts, heartbeat_gap=42.0, systemd_crash=True)
                replay_ms = (time.perf_counter() - t_rep) * 1000.0
            finally:
                conn.close()
    finally:
        recorder._last_prune_time = orig_prune_time

    mean_ms = sum(tick_latencies_ms) / len(tick_latencies_ms) if tick_latencies_ms else 0.0
    max_ms = max(tick_latencies_ms) if tick_latencies_ms else 0.0
    sorted_ms = sorted(tick_latencies_ms)
    p95_ms = sorted_ms[int(0.95 * (len(sorted_ms) - 1))] if sorted_ms else 0.0

    summary = {
        "subsystem": "blackbox",
        "ticks": num_ticks,
        "rows_replayed": rep["total_rows"],
        "mean_tick_ms": round(mean_ms, 3),
        "p95_tick_ms": round(p95_ms, 3),
        "max_tick_ms": round(max_ms, 3),
        "replay_ms": round(replay_ms, 3),
    }
    print(
        f"[overhead:blackbox] Ticks: {summary['ticks']} | "
        f"Write latency mean={summary['mean_tick_ms']:.2f} ms, "
        f"p95={summary['p95_tick_ms']:.2f} ms, max={summary['max_tick_ms']:.2f} ms | "
        f"Replay+context={summary['replay_ms']:.2f} ms"
    )
    return summary


def run_unified_benchmark(
    num_ticks: int = 40,
    subsystems: list[str] | None = None,
    *,
    include_cprofile: bool = False,
    include_hotspots: bool = False,
) -> dict:
    """
    Run isolated resource + latency benchmarks across OS Doctor, FocusOS, and BlackBox
    without touching live SQLite databases.
    """
    selected = subsystems or ["os_doctor", "focusos", "blackbox"]
    runners = {
        "os_doctor": calculate_overhead if include_cprofile else run_osd,
        "focusos": run_focusos,
        "blackbox": run_blackbox,
    }

    profiler = ResourceProfiler(interval=0.01)
    results: dict[str, dict] = {}
    for name in selected:
        runner = runners[name]
        prof = profiler.run_profile(runner, num_ticks)
        sub_summary = dict(prof["result"] or {})
        sub_summary.update({
            "duration_sec": round(prof["duration_sec"], 4),
            "initial_ram_mb": round(prof["initial_ram_mb"], 3),
            "peak_ram_mb": round(prof["peak_ram_mb"], 3),
            "ram_overhead_mb": round(prof["ram_overhead_mb"], 3),
            "avg_cpu_pct": round(prof["avg_cpu_pct"], 2),
            "peak_cpu_pct": round(prof["peak_cpu_pct"], 2),
        })
        results[name] = sub_summary

    if include_hotspots:
        results["focusos_hotspots"] = profile_focusos_hotspots(iterations=50, sqlite_rows=50_000)

    print("\n" + "=" * 78)
    print("                 COGNIOS UNIFIED SUBSYSTEM BENCHMARK SUMMARY")
    print("=" * 78)
    print(
        f"{'Subsystem':<14} {'Ticks':>6} {'Mean (ms)':>10} {'P95 (ms)':>10} "
        f"{'Max (ms)':>10} {'Avg CPU%':>9} {'RAM Δ (MB)':>11}"
    )
    print("-" * 78)
    for name in selected:
        entry = results[name]
        print(
            f"{name:<14} {entry['ticks']:>6d} {entry['mean_tick_ms']:>10.3f} "
            f"{entry['p95_tick_ms']:>10.3f} {entry['max_tick_ms']:>10.3f} "
            f"{entry['avg_cpu_pct']:>8.1f}% {entry['ram_overhead_mb']:>+10.2f}"
        )
    print("=" * 78)
    return results


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Unified latency, CPU, and memory benchmark for OS Doctor, FocusOS, and BlackBox."
    )
    parser.add_argument(
        "--subsystem",
        choices=("all", "os_doctor", "focusos", "blackbox"),
        default="all",
        help="Subsystem(s) to benchmark (default: all).",
    )
    parser.add_argument(
        "--ticks",
        type=int,
        default=40,
        help="Number of benchmark ticks per subsystem (default: 40).",
    )
    parser.add_argument(
        "--cprofile",
        action="store_true",
        help="Include cProfile top-20 cumulative call breakdown for OS Doctor.",
    )
    parser.add_argument(
        "--hotspots",
        action="store_true",
        help="Also run the 50k-row FocusOS Rust vs Python hotspot benchmark.",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="Print final benchmark report as JSON.",
    )
    args = parser.parse_args(argv)

    subsystems = (
        ["os_doctor", "focusos", "blackbox"]
        if args.subsystem == "all"
        else [args.subsystem]
    )
    results = run_unified_benchmark(
        num_ticks=max(1, args.ticks),
        subsystems=subsystems,
        include_cprofile=args.cprofile,
        include_hotspots=args.hotspots,
    )
    if args.json:
        print(json.dumps(results, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
