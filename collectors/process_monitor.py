"""
FocusOS Process Telemetry Collection Module
Provides genuine, continuous per-process resource telemetry directly from Linux kernel
(/proc and psutil), calculating real deltas across sampling intervals, validating PID
lifecycle to prevent reuse corruption, and reporting complete process governance metrics.
"""

import contextlib
from collections import deque
import multiprocessing
import os
import sys
import time
import threading
from datetime import datetime, timezone
from typing import Callable, Deque, Dict, List, Optional, Tuple

from focusos.kernel import get_rust_kernel, is_rust_kernel_active

try:
    _CLK_TCK = float(os.sysconf("SC_CLK_TCK"))
except (AttributeError, ValueError, OSError):
    _CLK_TCK = 100.0

try:
    _PAGE_SIZE = max(1, int(os.sysconf("SC_PAGE_SIZE")))
except (AttributeError, ValueError, OSError):
    _PAGE_SIZE = 4096


_DEFAULT_EXCLUDE_EXACT_NAMES: frozenset = frozenset({
    "chrome_crashpad_handler",
    "nacl_helper",
    "chrome_sandbox",
})
_DEFAULT_EXCLUDE_SUBSTRINGS: tuple = (
    "cognios",
    "streamlit",
)


def _default_is_excluded_process(name: str) -> bool:
    n = (name or "").lower()
    if n in _DEFAULT_EXCLUDE_EXACT_NAMES:
        return True
    return any(sub in n for sub in _DEFAULT_EXCLUDE_SUBSTRINGS)


def _resolve_exclude_fn() -> Callable[[str], bool]:
    l1_mod = sys.modules.get("collectors.layer1_system")
    if l1_mod is not None and hasattr(l1_mod, "_is_excluded_process"):
        return l1_mod._is_excluded_process
    return _default_is_excluded_process


def _can_use_rust_proc_scanner(psutil_mod=None) -> bool:
    """Return True when the Linux Rust /proc scanner should be used instead of psutil."""
    if sys.platform != "linux":
        return False
    kernel = get_rust_kernel()
    if kernel is None or not hasattr(kernel, "RustProcScanner"):
        return False
    if psutil_mod is None:
        psutil_mod = sys.modules.get("psutil")
    if psutil_mod is not None:
        piter = getattr(psutil_mod, "process_iter", None)
        if (
            getattr(piter, "__module__", None) != "psutil"
            or getattr(piter, "__name__", None) != "process_iter"
        ):
            return False
    exclude_fn = _resolve_exclude_fn()
    if (
        getattr(exclude_fn, "__name__", None)
        not in ("_default_is_excluded_process", "_is_excluded_process")
        or getattr(exclude_fn, "__module__", None)
        not in (__name__, "collectors.layer1_system")
    ):
        return False
    return True


def _format_bytes_human(num_bytes: int) -> str:
    """Formats bytes into human readable string (B, KB, MB, GB)."""
    val = float(num_bytes)
    for unit in ["B", "KB", "MB", "GB", "TB"]:
        if abs(val) < 1024.0 or unit == "TB":
            return f"{val:.1f} {unit}"
        val /= 1024.0
    return f"{num_bytes} B"


def _oneshot_ctx(proc):
    oneshot = getattr(proc, "oneshot", None)
    if callable(oneshot):
        ctx = oneshot()
        if hasattr(ctx, "__enter__") and hasattr(ctx, "__exit__"):
            return ctx
    return contextlib.nullcontext()


def _extract_proc_and_create_time(proc, psutil_mod):
    """
    Return (live_proc, create_time), detecting in-place psutil._pmap PID reuse
    via /proc/<pid>/stat starttime jiffies without extra syscalls when cached.
    """
    impl = getattr(proc, "_proc", None)
    parse_stat = getattr(impl, "_parse_stat_file", None)
    if callable(parse_stat):
        stat_vals = parse_stat()
        cached_rel_ctime = getattr(impl, "_ctime", None)
        pslinux = getattr(psutil_mod, "_pslinux", None)
        clock_ticks = getattr(pslinux, "CLOCK_TICKS", None)
        if cached_rel_ctime is not None and clock_ticks:
            live_rel_ctime = float(stat_vals["create_time"]) / float(clock_ticks)
            if abs(live_rel_ctime - float(cached_rel_ctime)) > 1e-4:
                fresh_proc = psutil_mod.Process(proc.pid)
                pmap = getattr(psutil_mod, "_pmap", None)
                if isinstance(pmap, dict):
                    pmap[proc.pid] = fresh_proc
                return fresh_proc, fresh_proc.create_time()

    info = getattr(proc, "info", None)
    if isinstance(info, dict) and info.get("create_time") is not None:
        return proc, float(info["create_time"])
    return proc, float(proc.create_time())


def _safe_read_num_fds(proc, expected_create_time: float, psutil_mod) -> int:
    """Read open file descriptor count for a single process, verifying PID identity."""
    try:
        with _oneshot_ctx(proc):
            live_proc, live_ct = _extract_proc_and_create_time(proc, psutil_mod)
            if abs(live_ct - expected_create_time) > 1e-4:
                return 0
            num_fds_fn = getattr(live_proc, "num_fds", None)
            if callable(num_fds_fn):
                return int(num_fds_fn())
    except (
        psutil_mod.NoSuchProcess,
        psutil_mod.AccessDenied,
        psutil_mod.ZombieProcess,
        AttributeError,
        OSError,
    ):
        pass
    return 0


class ProcessTracker:
    def __init__(
        self,
        pid: int,
        proc,
        create_time: float,
        initial_cputime: float,
        sample_time: float,
        window_ticks: int = 5,
    ):
        self.pid = pid
        self.proc = proc
        self.create_time = create_time
        self.last_cputime = initial_cputime
        self.last_time = sample_time
        self.last_cpu_percent = 0.0
        self.cpu_window: Deque[float] = deque(maxlen=max(1, int(window_ticks)))
        self.ram_window: Deque[float] = deque(maxlen=max(1, int(window_ticks)))
        self.ppid: int = 0
        self.name: str = "Unknown"
        self.status: str = "unknown"
        self.rss_bytes: int = 0
        self.rss_mb: float = 0.0
        self.memory_percent: float = 0.0


class ProcessMonitor:
    """
    Thread-safe continuous process telemetry engine.
    Ensures accurate multicore process CPU reporting, memory RSS attribution,
    and kernel scheduling governance metadata using (pid, create_time) tracking.
    """

    def __init__(self, total_cores: Optional[int] = None):
        self._lock = threading.Lock()
        self.total_cores = total_cores or multiprocessing.cpu_count() or 1
        self._tracked: Dict[Tuple[int, float], ProcessTracker] = {}
        self._last_sample_time: float = 0.0
        self._last_results: List[dict] = []
        self._last_all_candidates: List[dict] = []
        self._last_results_complete: bool = False
        self._total_system_ram: int = 1
        self._rust_scanner = None
        self._rust_primed: bool = False

        try:
            import psutil
            self._total_system_ram = psutil.virtual_memory().total or 1
        except Exception:
            pass

    def _get_rust_scanner(self):
        if self._rust_scanner is None:
            kernel = get_rust_kernel()
            if kernel is not None and hasattr(kernel, "RustProcScanner"):
                self._rust_scanner = kernel.RustProcScanner(
                    proc_root="/proc",
                    window_ticks=5,
                    total_cores=self.total_cores,
                    total_system_ram=max(0, int(self._total_system_ram)),
                    clk_tck=_CLK_TCK,
                    page_size=_PAGE_SIZE,
                )
        return self._rust_scanner

    def sample(self, top_n: int = 25, min_interval_sec: float = 0.1) -> List[dict]:
        """
        Samples all active running processes in a single /proc pass, computing real
        CPU% deltas from cpu_times() keyed by (pid, create_time).
        """
        import psutil

        with self._lock:
            mono_now = time.monotonic()
            iso_now = datetime.now(timezone.utc).isoformat(timespec="microseconds")
            dt_since_last = mono_now - self._last_sample_time

            if _can_use_rust_proc_scanner(psutil):
                scanner = self._get_rust_scanner()
                if scanner is not None:
                    if not self._rust_primed or dt_since_last > 10.0:
                        scanner.prime(now=mono_now)
                        self._rust_primed = True
                        if min_interval_sec > 0:
                            time.sleep(min_interval_sec)
                        mono_now = time.monotonic()
                        iso_now = datetime.now(timezone.utc).isoformat(timespec="microseconds")
                    elif 0.0 <= dt_since_last < min_interval_sec and self._last_results:
                        if top_n is not None and len(self._last_results) >= top_n:
                            return list(self._last_results[:top_n])
                        if top_n is None:
                            if self._last_results_complete:
                                return list(self._last_results)
                            if self._last_all_candidates:
                                by_pid = {item["pid"]: item for item in self._last_results}
                                merged = []
                                default_aff = list(range(self.total_cores))
                                for cand in self._last_all_candidates:
                                    enriched = by_pid.get(cand["pid"])
                                    if enriched is not None:
                                        merged.append(enriched)
                                    else:
                                        item = dict(cand)
                                        item.setdefault("nice", 0)
                                        item.setdefault("affinity", list(default_aff))
                                        item.setdefault("num_threads", 1)
                                        merged.append(item)
                                return merged

                    self._last_sample_time = mono_now
                    selected, all_candidates = scanner.sample_monitor(
                        top_n=top_n,
                        now=mono_now,
                        iso_timestamp=iso_now,
                    )
                    default_affinity = list(range(self.total_cores))
                    has_sched_getaffinity = hasattr(os, "sched_getaffinity")
                    for entry in selected:
                        if has_sched_getaffinity:
                            try:
                                entry["affinity"] = sorted(os.sched_getaffinity(int(entry["pid"])))
                            except (OSError, PermissionError, ValueError):
                                entry["affinity"] = list(default_affinity)
                        else:
                            entry["affinity"] = list(default_affinity)

                    self._last_all_candidates = all_candidates
                    self._last_results = selected
                    self._last_results_complete = (
                        top_n is None or len(all_candidates) <= len(selected)
                    )
                    return list(selected)

            if not self._tracked or dt_since_last > 10.0:
                self._prime_trackers(psutil)
                if min_interval_sec > 0:
                    time.sleep(min_interval_sec)
                mono_now = time.monotonic()
                iso_now = datetime.now(timezone.utc).isoformat(timespec="microseconds")
            elif 0.0 <= dt_since_last < min_interval_sec and self._last_results:
                if top_n is not None and len(self._last_results) >= top_n:
                    return list(self._last_results[:top_n])
                if top_n is None:
                    if self._last_results_complete:
                        return list(self._last_results)
                    if self._last_all_candidates:
                        by_pid = {item["pid"]: item for item in self._last_results}
                        merged = []
                        default_aff = list(range(self.total_cores))
                        for cand in self._last_all_candidates:
                            enriched = by_pid.get(cand["pid"])
                            if enriched is not None:
                                merged.append(enriched)
                            else:
                                item = dict(cand)
                                item.setdefault("nice", 0)
                                item.setdefault("affinity", list(default_aff))
                                item.setdefault("num_threads", 1)
                                merged.append(item)
                        return merged

            self._last_sample_time = mono_now
            seen_keys = set()
            candidates: List[Tuple[dict, object]] = []

            for raw_proc in psutil.process_iter():
                try:
                    with _oneshot_ctx(raw_proc):
                        proc, ct = _extract_proc_and_create_time(raw_proc, psutil)
                        with (_oneshot_ctx(proc) if proc is not raw_proc else contextlib.nullcontext()):
                            times = proc.cpu_times()
                            proc_mono = time.monotonic()
                            cur_cputime = float(times.user + times.system)
                            pid = proc.pid
                            key = (pid, ct)
                            seen_keys.add(key)

                            tracker = self._tracked.get(key)
                            if tracker is not None:
                                tracker.proc = proc
                                dt = proc_mono - tracker.last_time
                                if dt > 0:
                                    delta_cputime = cur_cputime - tracker.last_cputime
                                    cpu_pct = round(max(0.0, (delta_cputime / dt) * 100.0), 1)
                                else:
                                    cpu_pct = tracker.last_cpu_percent
                                tracker.last_cputime = cur_cputime
                                tracker.last_time = proc_mono
                                tracker.last_cpu_percent = cpu_pct
                            else:
                                self._tracked[key] = ProcessTracker(
                                    pid=pid,
                                    proc=proc,
                                    create_time=ct,
                                    initial_cputime=cur_cputime,
                                    sample_time=proc_mono,
                                )
                                cpu_pct = 0.0

                            cpu_normalized = round(cpu_pct / max(1, self.total_cores), 2)
                            mem_info = proc.memory_info()
                            rss_bytes = int(mem_info.rss)
                            rss_mb = round(rss_bytes / (1024.0 * 1024.0), 2)
                            mem_pct = round((rss_bytes / self._total_system_ram) * 100.0, 2)
                            name = proc.name() or f"proc_{pid}"
                            status = proc.status() or "unknown"

                            candidates.append((
                                {
                                    "pid": pid,
                                    "name": name,
                                    "cpu": cpu_pct,
                                    "cpu_percent": cpu_pct,
                                    "cpu_normalized": cpu_normalized,
                                    "ram": mem_pct,
                                    "memory_percent": mem_pct,
                                    "rss_bytes": rss_bytes,
                                    "rss_mb": rss_mb,
                                    "memory_rss_mb": rss_mb,
                                    "rss_human": _format_bytes_human(rss_bytes),
                                    "status": status,
                                    "create_time": ct,
                                    "timestamp": iso_now,
                                    "is_valid": True,
                                },
                                proc,
                            ))
                except (psutil.NoSuchProcess, psutil.AccessDenied, psutil.ZombieProcess):
                    continue

            for stale_key in list(self._tracked.keys()):
                if stale_key not in seen_keys:
                    self._tracked.pop(stale_key, None)

            candidates.sort(key=lambda item: (item[0]["cpu"], item[0]["ram"]), reverse=True)
            self._last_all_candidates = [item[0] for item in candidates]
            selected = candidates[:top_n] if top_n else candidates

            results: List[dict] = []
            default_affinity = list(range(self.total_cores))
            for entry, proc in selected:
                with _oneshot_ctx(proc):
                    try:
                        entry["nice"] = proc.nice()
                    except (psutil.NoSuchProcess, psutil.AccessDenied, psutil.ZombieProcess, AttributeError):
                        entry["nice"] = 0
                    try:
                        entry["affinity"] = proc.cpu_affinity()
                    except (psutil.NoSuchProcess, psutil.AccessDenied, psutil.ZombieProcess, AttributeError):
                        entry["affinity"] = list(default_affinity)
                    try:
                        entry["num_threads"] = proc.num_threads()
                    except (psutil.NoSuchProcess, psutil.AccessDenied, psutil.ZombieProcess, AttributeError):
                        entry["num_threads"] = 1
                results.append(entry)

            self._last_results = results
            self._last_results_complete = (top_n is None or len(candidates) <= len(results))
            return list(results)

    def _prime_trackers(self, psutil):
        """Discovers current running processes and establishes initial CPU time baselines."""
        self._tracked.clear()
        for raw_proc in psutil.process_iter():
            try:
                with _oneshot_ctx(raw_proc):
                    proc, ct = _extract_proc_and_create_time(raw_proc, psutil)
                    with (_oneshot_ctx(proc) if proc is not raw_proc else contextlib.nullcontext()):
                        times = proc.cpu_times()
                        proc_mono = time.monotonic()
                        self._tracked[(proc.pid, ct)] = ProcessTracker(
                            pid=proc.pid,
                            proc=proc,
                            create_time=ct,
                            initial_cputime=float(times.user + times.system),
                            sample_time=proc_mono,
                        )
            except (psutil.NoSuchProcess, psutil.AccessDenied, psutil.ZombieProcess):
                continue


class ProcessSnapshotPublisher:
    """
    Thread-safe 1 Hz process snapshot publisher shared across Layer 1, Layer 2,
    and FocusOS daemon loops.

    Executes a single psutil.process_iter() sweep per 1 Hz tick, tracking per-PID
    CPU deltas from cpu_times() keyed by (pid, create_time) and maintaining an
    in-memory rolling 5-tick window for Layer 2 peak/average scoring.
    """

    def __init__(
        self,
        interval_sec: float = 1.0,
        window_ticks: int = 5,
        total_cores: Optional[int] = None,
    ):
        self._lock = threading.RLock()
        self._cond = threading.Condition(self._lock)
        self.interval_sec = float(interval_sec)
        self.window_ticks = max(1, int(window_ticks))
        self.total_cores = total_cores or multiprocessing.cpu_count() or 1
        self._tracked: Dict[Tuple[int, float], ProcessTracker] = {}
        self._latest_snapshot: Optional[dict] = None
        self._latest_mono: float = 0.0
        self._tick_seq: int = 0
        self._delta_tick_count: int = 0
        self._has_primed: bool = False
        self._thread: Optional[threading.Thread] = None
        self._stop_event: Optional[threading.Event] = None
        self._total_system_ram: int = 1
        self._rust_scanner = None
        self._using_rust_backend: bool = False

        try:
            import psutil
            self._total_system_ram = psutil.virtual_memory().total or 1
        except Exception:
            pass

    def _get_rust_scanner(self):
        if self._rust_scanner is None:
            kernel = get_rust_kernel()
            if kernel is not None and hasattr(kernel, "RustProcScanner"):
                self._rust_scanner = kernel.RustProcScanner(
                    proc_root="/proc",
                    window_ticks=self.window_ticks,
                    total_cores=self.total_cores,
                    total_system_ram=max(0, int(self._total_system_ram)),
                    clk_tck=_CLK_TCK,
                    page_size=_PAGE_SIZE,
                )
        return self._rust_scanner

    def reset(self) -> None:
        """Clears cached baselines and rolling windows (primarily for isolated tests)."""
        with self._cond:
            self._tracked.clear()
            if self._rust_scanner is not None:
                self._rust_scanner.reset()
            self._using_rust_backend = False
            self._latest_snapshot = None
            self._latest_mono = 0.0
            self._tick_seq = 0
            self._delta_tick_count = 0
            self._has_primed = False

    def is_running(self) -> bool:
        with self._lock:
            return bool(
                self._thread is not None
                and self._thread.is_alive()
                and (self._stop_event is None or not self._stop_event.is_set())
            )

    @property
    def tick_count(self) -> int:
        with self._lock:
            return self._tick_seq

    @property
    def delta_tick_count(self) -> int:
        with self._lock:
            return self._delta_tick_count

    def has_snapshot(self, max_age_sec: float = 5.0) -> bool:
        with self._lock:
            if self._latest_snapshot is None:
                return False
            return (time.monotonic() - self._latest_mono) <= max_age_sec

    def start(self, stop_event: Optional[threading.Event] = None) -> threading.Thread:
        """
        Primes the initial snapshot synchronously and starts the 1 Hz background
        publisher thread if not already running.
        """
        old_thread = None
        with self._lock:
            if self.is_running():
                return self._thread  # type: ignore[return-value]
            if self._thread is not None and not self._thread.is_alive():
                old_thread = self._thread
                self._thread = None

        if old_thread is not None:
            old_thread.join(timeout=0.5)

        with self._cond:
            if self.is_running():
                return self._thread  # type: ignore[return-value]
            self._stop_event = stop_event if stop_event is not None else threading.Event()
            if self._latest_mono == 0.0 or (time.monotonic() - self._latest_mono) > 5.0:
                self._tracked.clear()
                if self._rust_scanner is not None:
                    self._rust_scanner.reset()
                self._using_rust_backend = False
                self._latest_snapshot = None
                self._tick_seq = 0
                self._delta_tick_count = 0
                self._has_primed = False

            # Synchronous baseline tick at t=0 so consumers have immediate Layer 1 counts
            start_mono = time.monotonic()
            self.tick(collect_layer1_status=True)

            thread = threading.Thread(
                target=self._run_loop,
                args=(self._stop_event, start_mono),
                name="cognios-proc-publisher",
                daemon=True,
            )
            self._thread = thread
            thread.start()
            return thread

    def stop(self, timeout: float = 2.0) -> None:
        thread = None
        with self._lock:
            if self._stop_event is not None:
                self._stop_event.set()
            thread = self._thread
        if thread is not None and thread.is_alive() and thread is not threading.current_thread():
            thread.join(timeout=timeout)

    def _run_loop(self, stop_event: threading.Event, anchor_mono: float) -> None:
        next_deadline = anchor_mono + self.interval_sec
        while not stop_event.is_set():
            wait_sec = max(0.0, next_deadline - time.monotonic())
            if stop_event.wait(timeout=wait_sec):
                break
            try:
                self.tick(collect_layer1_status=True)
            except Exception:
                pass
            next_deadline += self.interval_sec
            now_mono = time.monotonic()
            if next_deadline < now_mono - self.interval_sec:
                next_deadline = now_mono + self.interval_sec

    def wait_for_delta_tick(self, stop_event: Optional[threading.Event] = None, timeout: float = 1.5) -> bool:
        """Waits until at least one CPU delta tick has been recorded or timeout expires."""
        deadline = time.monotonic() + max(0.0, timeout)
        with self._cond:
            while self._delta_tick_count < 1:
                if stop_event is not None and stop_event.is_set():
                    return False
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    return False
                self._cond.wait(timeout=min(remaining, 0.1))
            return True

    def tick(self, *, now: Optional[float] = None, collect_layer1_status: bool = True) -> dict:
        """
        Executes a single /proc sweep updating (pid, create_time) CPU deltas,
        rolling 5-tick CPU/RAM windows, and Layer 1 process aggregates.
        """
        import psutil

        exclude_fn = _resolve_exclude_fn()
        wall_now = time.time()

        with self._cond:
            if self._total_system_ram <= 1:
                try:
                    self._total_system_ram = psutil.virtual_memory().total or 1
                except Exception:
                    self._total_system_ram = 1

            if _can_use_rust_proc_scanner(psutil):
                scanner = self._get_rust_scanner()
                if scanner is not None:
                    call_mono = float(now) if now is not None else time.monotonic()
                    snapshot = scanner.tick(
                        now=call_mono,
                        collect_layer1_status=collect_layer1_status,
                    )
                    self._using_rust_backend = True
                    self._tick_seq = int(snapshot["tick_seq"])
                    self._delta_tick_count = int(snapshot["delta_tick_count"])
                    self._has_primed = True
                    self._latest_snapshot = snapshot
                    self._latest_mono = float(snapshot["monotonic"])
                    self._cond.notify_all()
                    return dict(snapshot)

            self._using_rust_backend = False

            seen_keys = set()
            had_any_delta = False

            total_processes = 0
            running_processes = 0
            sleeping_processes = 0
            zombie_processes = 0
            uninterruptible_d_state_count = 0

            process_data: List[Tuple[str, float, float]] = []
            num_threads_list: List[int] = []
            invol_by_pid: Dict[Tuple[int, float], int] = {}

            for raw_proc in psutil.process_iter():
                try:
                    with _oneshot_ctx(raw_proc):
                        proc, ct = _extract_proc_and_create_time(raw_proc, psutil)
                        with (_oneshot_ctx(proc) if proc is not raw_proc else contextlib.nullcontext()):
                            times = proc.cpu_times()
                            proc_mono = float(now) if now is not None else time.monotonic()
                            cur_cputime = float(times.user + times.system)

                            pid = proc.pid
                            name = proc.name() or ""
                            status = proc.status() or "unknown"
                            ppid = proc.ppid()

                            mem_info = proc.memory_info()
                            rss_bytes = int(mem_info.rss)
                            rss_mb = round(rss_bytes / (1024.0 * 1024.0), 3)
                            mem_pct = (rss_bytes / self._total_system_ram) * 100.0

                            total_processes += 1
                            if status == psutil.STATUS_RUNNING:
                                running_processes += 1
                            elif status == psutil.STATUS_SLEEPING:
                                sleeping_processes += 1
                            elif status == psutil.STATUS_ZOMBIE:
                                zombie_processes += 1
                            elif status == psutil.STATUS_DISK_SLEEP:
                                uninterruptible_d_state_count += 1

                            key = (pid, ct)
                            seen_keys.add(key)
                            tracker = self._tracked.get(key)

                            if tracker is not None:
                                tracker.proc = proc
                                dt = proc_mono - tracker.last_time
                                if dt > 0:
                                    cpu_pct = max(0.0, ((cur_cputime - tracker.last_cputime) / dt) * 100.0)
                                    tracker.last_cputime = cur_cputime
                                    tracker.last_time = proc_mono
                                    tracker.last_cpu_percent = cpu_pct
                                    tracker.cpu_window.append(cpu_pct)
                                    had_any_delta = True
                                else:
                                    cpu_pct = tracker.last_cpu_percent
                                tracker.ram_window.append(rss_mb)
                            else:
                                tracker = ProcessTracker(
                                    pid=pid,
                                    proc=proc,
                                    create_time=ct,
                                    initial_cputime=cur_cputime,
                                    sample_time=proc_mono,
                                    window_ticks=self.window_ticks,
                                )
                                tracker.ram_window.append(rss_mb)
                                self._tracked[key] = tracker
                                cpu_pct = 0.0

                            tracker.ppid = ppid
                            tracker.name = name or "Unknown"
                            tracker.status = status or "unknown"
                            tracker.rss_bytes = rss_bytes
                            tracker.rss_mb = rss_mb
                            tracker.memory_percent = mem_pct

                            if collect_layer1_status and not exclude_fn(name):
                                cpu_l1 = round(cpu_pct, 2)
                                mem_l1 = round(mem_pct, 2)
                                if cpu_l1 > 0.5 or mem_l1 > 0.5:
                                    process_data.append((name, cpu_l1, mem_l1))
                                try:
                                    num_threads_list.append(int(proc.num_threads()))
                                except (
                                    psutil.NoSuchProcess,
                                    psutil.AccessDenied,
                                    psutil.ZombieProcess,
                                    AttributeError,
                                ):
                                    pass
                                try:
                                    invol_by_pid[key] = int(proc.num_ctx_switches().involuntary)
                                except (
                                    psutil.NoSuchProcess,
                                    psutil.AccessDenied,
                                    psutil.ZombieProcess,
                                    AttributeError,
                                    NotImplementedError,
                                ):
                                    pass

                except (psutil.NoSuchProcess, psutil.AccessDenied, psutil.ZombieProcess):
                    continue

            for stale_key in list(self._tracked.keys()):
                if stale_key not in seen_keys:
                    self._tracked.pop(stale_key, None)

            snap_mono = float(now) if now is not None else time.monotonic()
            self._tick_seq += 1
            if self._has_primed and had_any_delta:
                self._delta_tick_count += 1
            self._has_primed = True

            snapshot = {
                "timestamp": wall_now,
                "monotonic": snap_mono,
                "tick_seq": self._tick_seq,
                "delta_tick_count": self._delta_tick_count,
                "total_processes": total_processes,
                "running_processes": running_processes,
                "sleeping_processes": sleeping_processes,
                "zombie_processes": zombie_processes,
                "uninterruptible_d_state_count": uninterruptible_d_state_count,
                "process_data": process_data,
                "num_threads": num_threads_list,
                "invol_by_pid": invol_by_pid,
            }
            self._latest_snapshot = snapshot
            self._latest_mono = snap_mono
            self._cond.notify_all()
            return dict(snapshot)

    def get_latest_snapshot(self, max_age_sec: Optional[float] = 5.0) -> Optional[dict]:
        """Returns a shallow copy of the latest snapshot if fresh, else None."""
        with self._lock:
            if self._latest_snapshot is None:
                return None
            if max_age_sec is not None and (time.monotonic() - self._latest_mono) > max_age_sec:
                return None
            snap = dict(self._latest_snapshot)
            snap["process_data"] = list(snap["process_data"])
            snap["num_threads"] = list(snap["num_threads"])
            snap["invol_by_pid"] = dict(snap["invol_by_pid"])
            return snap

    def get_layer2_snapshot(
        self,
        top_n: int = 15,
        include_top_ram_fds: bool = True,
    ) -> Tuple[List[dict], List[dict], dict]:
        """
        Builds Layer 2 top-CPU and top-RAM process lists from the rolling 5-tick
        in-memory window, reading num_fds() ONLY for the top-5 RAM processes.
        """
        import psutil

        with self._lock:
            use_rust = (
                self._using_rust_backend
                and self._rust_scanner is not None
                and is_rust_kernel_active()
            )
            rust_scanner = self._rust_scanner if use_rust else None

        if rust_scanner is not None:
            return rust_scanner.get_layer2_snapshot(
                top_n=top_n,
                include_top_ram_fds=include_top_ram_fds,
            )

        with self._lock:
            entries: List[Tuple[dict, object, float]] = []
            current_states: dict = {}

            for (pid, ct), tracker in self._tracked.items():
                cpu_s = list(tracker.cpu_window)
                if cpu_s:
                    cpu_avg = round(sum(cpu_s) / len(cpu_s), 2)
                    cpu_peak = round(max(cpu_s), 2)
                    cpu_score = round(0.6 * cpu_peak + 0.4 * cpu_avg, 2)
                else:
                    cpu_avg = cpu_peak = cpu_score = 0.0

                ram_s = list(tracker.ram_window)
                if ram_s:
                    ram_avg = round(sum(ram_s) / len(ram_s), 3)
                    ram_peak = round(max(ram_s), 3)
                    ram_score = round(0.6 * ram_peak + 0.4 * ram_avg, 3)
                else:
                    ram_avg = ram_peak = ram_score = round(tracker.rss_mb, 3)

                record = {
                    "pid": pid,
                    "ppid": tracker.ppid,
                    "name": tracker.name or "Unknown",
                    "status": tracker.status or "unknown",
                    "cpu_peak": cpu_peak,
                    "ram_peak": ram_peak,
                    "open_fds": 0,
                    "cpu_score": cpu_score,
                    "ram_score": ram_score,
                }
                entries.append((record, tracker.proc, ct))
                current_states[(pid, ct)] = {
                    "last_cputime": tracker.last_cputime,
                    "timestamp": tracker.last_time,
                    "cpu_samples": cpu_s,
                    "ram_samples": ram_s,
                }

            cpu_sorted = sorted(entries, key=lambda item: item[0]["cpu_score"], reverse=True)
            ram_sorted = sorted(entries, key=lambda item: item[0]["ram_score"], reverse=True)

            top_cpu = [dict(item[0]) for item in (cpu_sorted[:top_n] if top_n else cpu_sorted)]
            selected_ram = ram_sorted[:top_n] if top_n else ram_sorted
            top_mem = [dict(item[0]) for item in selected_ram]
            top5_ram_targets = [
                (idx, selected_ram[idx][1], selected_ram[idx][0]["pid"], selected_ram[idx][2])
                for idx in range(min(5, len(selected_ram)))
            ]

        if include_top_ram_fds and top5_ram_targets:
            fds_by_pid: Dict[int, int] = {}
            for idx, proc_obj, pid, ct in top5_ram_targets:
                fds = _safe_read_num_fds(proc_obj, ct, psutil)
                top_mem[idx]["open_fds"] = fds
                fds_by_pid[pid] = fds
            for cpu_entry in top_cpu:
                if cpu_entry["pid"] in fds_by_pid:
                    cpu_entry["open_fds"] = fds_by_pid[cpu_entry["pid"]]

        return top_cpu, top_mem, current_states

    def get_focusos_processes(self, top_n: int = 20) -> List[dict]:
        """
        Returns deduplicated active processes with 2-second window cpu_percent and
        memory_rss_mb for FocusOS deterministic workload attribution (zero syscalls).
        """
        with self._lock:
            use_rust = (
                self._using_rust_backend
                and self._rust_scanner is not None
                and is_rust_kernel_active()
            )
            rust_scanner = self._rust_scanner if use_rust else None

        if rust_scanner is not None:
            return rust_scanner.get_focusos_processes(top_n=top_n)

        with self._lock:
            all_procs: List[dict] = []
            for (pid, _ct), tracker in self._tracked.items():
                recent_cpu = list(tracker.cpu_window)[-2:]
                cpu_pct = round(sum(recent_cpu) / len(recent_cpu), 2) if recent_cpu else 0.0
                rss_mb = round(tracker.rss_mb, 3)
                all_procs.append({
                    "pid": pid,
                    "name": tracker.name or "",
                    "cpu_percent": cpu_pct,
                    "memory_rss_mb": rss_mb,
                })

            top_by_cpu = sorted(all_procs, key=lambda p: p["cpu_percent"], reverse=True)[:top_n]
            top_by_ram = sorted(all_procs, key=lambda p: p["memory_rss_mb"], reverse=True)[:top_n]

            seen_pids = set()
            merged: List[dict] = []
            for proc_dict in top_by_cpu + top_by_ram:
                pid = proc_dict["pid"]
                if pid in seen_pids:
                    continue
                seen_pids.add(pid)
                merged.append(proc_dict)
            return merged


# Module singletons
_GLOBAL_PROCESS_MONITOR = ProcessMonitor()
_GLOBAL_PROCESS_PUBLISHER = ProcessSnapshotPublisher()


def get_process_monitor() -> ProcessMonitor:
    """Returns the singleton ProcessMonitor instance."""
    return _GLOBAL_PROCESS_MONITOR


def get_process_publisher() -> ProcessSnapshotPublisher:
    """Returns the singleton 1 Hz ProcessSnapshotPublisher instance."""
    return _GLOBAL_PROCESS_PUBLISHER


def sample_top_processes(top_n: int = 15) -> List[dict]:
    """Convenience helper to sample the top active system processes."""
    return _GLOBAL_PROCESS_MONITOR.sample(top_n=top_n)
