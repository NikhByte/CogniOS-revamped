"""Layer 2 process telemetry collection."""
import time
from typing import Optional

from collectors.process_monitor import ProcessSnapshotPublisher, get_process_publisher


def collect_layer2_metrics(
    prev_states=None,
    top_n=15,
    *,
    publisher: Optional[ProcessSnapshotPublisher] = None,
    sample_ticks: int = 5,
    tick_interval_sec: float = 1.0,
    include_top_ram_fds: bool = True,
):
    """
    Collects top CPU and RAM process snapshots keyed by (pid, create_time) using
    cpu_times() deltas and reading num_fds() only for the top-5 RAM processes.

    When the shared 1 Hz ProcessSnapshotPublisher is running (or passed explicitly),
    reads directly from its rolling 5-tick in-memory window without blocking or
    sweeping /proc. Standalone callers run a local 5-tick cpu_times() pass.
    """
    if prev_states is None:
        prev_states = {}

    active_pub = publisher
    if active_pub is None:
        global_pub = get_process_publisher()
        if global_pub.is_running() and global_pub.has_snapshot(max_age_sec=5.0):
            active_pub = global_pub

    if active_pub is not None:
        return active_pub.get_layer2_snapshot(
            top_n=top_n,
            include_top_ram_fds=include_top_ram_fds,
        )

    standalone_pub = ProcessSnapshotPublisher(
        interval_sec=tick_interval_sec,
        window_ticks=max(1, int(sample_ticks)),
    )
    standalone_pub.tick(collect_layer1_status=False)
    for _ in range(max(1, int(sample_ticks))):
        if tick_interval_sec > 0:
            time.sleep(tick_interval_sec)
        standalone_pub.tick(collect_layer1_status=False)

    return standalone_pub.get_layer2_snapshot(
        top_n=top_n,
        include_top_ram_fds=include_top_ram_fds,
    )
