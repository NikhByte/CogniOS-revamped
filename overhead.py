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


if __name__ == "__main__":
    profiler = ResourceProfiler(interval=0.02)
    profiler.run_profile(calculate_overhead, 40)
