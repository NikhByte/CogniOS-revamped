import subprocess
import threading
import time

import config
from logging_utils import get_layer_logger

_latest = {}
_latest_mono = 0.0
_lock = threading.Lock()


def update_metrics(metrics):
    global _latest_mono
    with _lock:
        _latest.clear()
        _latest.update(metrics)
        _latest_mono = time.monotonic()


def get_latest_metrics(max_age_sec: float = 5.0):
    """Returns a shallow copy of the latest Layer 1 metrics if fresh, else None."""
    with _lock:
        if not _latest:
            return None
        if max_age_sec is not None and (time.monotonic() - _latest_mono) > max_age_sec:
            return None
        return _latest.copy()


def notify(title, msg, urgency="normal"):
    logger = get_layer_logger("notifier")
    try:
        result = subprocess.run(
            ["notify-send", "-a", "CogniOS", "-u", urgency, title, msg],
            capture_output=True,
            text=True,
            timeout=5,
        )
        if result.returncode:
            logger.warning("notify-send failed: %s", result.stderr.strip())
    except (OSError, subprocess.SubprocessError) as exc:
        logger.warning("notify-send failed: %s", exc)


def notify_critical(msg):
    notify("CogniOS Critical", msg, urgency="critical")


def _get_notifier_thresholds() -> tuple[tuple[str, str, float], ...]:
    """Return dynamic alert thresholds sourced from config and live overrides."""
    config.reload_config_overrides_if_changed()
    return (
        ("cpu_usage_percent", "CPU", float(getattr(config, "BLACKBOX_CPU_CRITICAL", 90.0))),
        ("memory_percent", "RAM", float(getattr(config, "BLACKBOX_MEM_CRITICAL", 90.0))),
        ("disk_usage_percent", "Disk", 90.0),
        ("swap_percent", "Swap", float(getattr(config, "BLACKBOX_SWAP_CRITICAL", 80.0))),
        ("max_temp", "Temperature", float(getattr(config, "BLACKBOX_TEMP_CRITICAL", 85.0))),
    )


def run_notifier(stop_event):
    last_alerts = {}
    last_summary = time.monotonic()

    def percent(key):
        value = metrics.get(key)
        return f"{value:.1f}%" if isinstance(value, (int, float)) else "N/A"

    while not stop_event.is_set():
        with _lock:
            metrics = _latest.copy()

        thresholds = _get_notifier_thresholds()
        now = time.monotonic()
        for key, label, limit in thresholds:
            value = metrics.get(key)
            if isinstance(value, (int, float)) and value > limit:
                if now - last_alerts.get(key, now - 600) >= 600:
                    unit = "C" if key == "max_temp" else "%"
                    notify_critical(f"{label} is {value:.1f}{unit} (limit {limit}{unit}).")
                    last_alerts[key] = now

        if now - last_summary >= 7200:
            notify(
                "CogniOS Status",
                f"CPU: {percent('cpu_usage_percent')}, "
                f"RAM: {percent('memory_percent')}, "
                f"Disk: {percent('disk_usage_percent')}, "
                f"Battery: {percent('battery_percent')}",
            )
            last_summary = now

        stop_event.wait(10)
