"""Math functions for resource attribution and workload scoring (Rust PyO3 + pure-Python fallback)."""

from __future__ import annotations

import math
import os
import sys

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import config
from focusos.kernel import get_rust_kernel


def _finite_or_zero(val: float) -> float:
    try:
        f = float(val)
    except (TypeError, ValueError):
        return 0.0
    return f if math.isfinite(f) else 0.0


def compute_cpu_attribution_py(
    bucket_cpu_sum: float,
    system_cpu_used: float,
    total_cores: int = 1,
    denominator: str = "active_load",
) -> float:
    """Pure-Python reference implementation of CPU Resource Attribution Score."""
    b_cpu = _finite_or_zero(bucket_cpu_sum)
    s_cpu = _finite_or_zero(system_cpu_used)
    if s_cpu <= 0.1 or b_cpu <= 0.0:
        return 0.0

    cores = max(1, int(total_cores))
    bucket_norm_cpu = b_cpu / cores

    if denominator == "host_capacity":
        attr = bucket_norm_cpu / 100.0
    else:
        attr = bucket_norm_cpu / max(s_cpu, 0.1)

    return min(1.0, max(0.0, round(attr, 4)))


def compute_ram_attribution_py(
    bucket_rss_mb: float,
    system_rss_used_mb: float,
    denominator: str = "used_memory",
) -> float:
    """Pure-Python reference implementation of RAM Resource Attribution Score."""
    b_ram = _finite_or_zero(bucket_rss_mb)
    s_ram = _finite_or_zero(system_rss_used_mb)
    if s_ram <= 1.0 or b_ram <= 0.0:
        return 0.0

    attr = b_ram / s_ram
    return min(1.0, max(0.0, round(attr, 4)))


_EVIDENCE_WEIGHTS = {
    "COMPILATION": 1.0,
    "GAMING": 0.9,
    "MEDIA_PROCESSING": 0.85,
    "VIDEO_CALL": 0.80,
    "CODING": 0.7,
    "BROWSING": 0.7,
}


def compute_evidence_score_py(matched_proc_count: int, bucket: str) -> float:
    """Pure-Python reference implementation of process identity evidence score."""
    if matched_proc_count <= 0:
        return 0.0

    weight = _EVIDENCE_WEIGHTS.get(bucket, 0.6)
    score = int(matched_proc_count) * weight
    return round(score, 2)


def compute_workload_score_py(
    cpu_attr: float,
    ram_attr: float,
    evidence_score: float,
    persistence_ratio: float = 1.0 / 8.0,
    weights: dict | None = None,
) -> float:
    """Pure-Python reference implementation of multi-dimensional Workload Dominance Score."""
    c_attr = _finite_or_zero(cpu_attr)
    r_attr = _finite_or_zero(ram_attr)
    ev = _finite_or_zero(evidence_score)
    p_ratio = min(1.0, max(0.0, _finite_or_zero(persistence_ratio)))

    if c_attr <= 0.0 and r_attr <= 0.0 and ev <= 0.0:
        return 0.0

    if weights is None:
        weights = {
            "cpu": float(getattr(config, "RULE_SCORE_WEIGHT_CPU", 0.55)),
            "ram": float(getattr(config, "RULE_SCORE_WEIGHT_RAM", 0.20)),
            "evidence": float(getattr(config, "RULE_SCORE_WEIGHT_EVIDENCE", 0.15)),
            "persistence": float(getattr(config, "RULE_SCORE_WEIGHT_PERSISTENCE", 0.10)),
        }

    norm_evidence = min(1.0, max(0.0, ev / 3.0))

    score = (
        _finite_or_zero(weights["cpu"]) * c_attr
        + _finite_or_zero(weights["ram"]) * r_attr
        + _finite_or_zero(weights["evidence"]) * norm_evidence
        + _finite_or_zero(weights["persistence"]) * p_ratio
    )

    return round(score, 4)


def compute_cpu_attribution(
    bucket_cpu_sum: float,
    system_cpu_used: float,
    total_cores: int = 1,
    denominator: str = "active_load",
    *,
    per_core_floor: bool = False,
    max_proc_cpu: float = 0.0,
    matched_proc_count: int = 1,
) -> float:
    """Calculates CPU Resource Attribution Score via Rust PyO3 (with pure-Python fallback and optional per-core floor)."""
    rk = get_rust_kernel()
    if rk is not None:
        attr = float(
            rk.compute_cpu_attribution_rs(
                float(bucket_cpu_sum),
                float(system_cpu_used),
                int(total_cores),
                str(denominator),
            )
        )
    else:
        attr = compute_cpu_attribution_py(bucket_cpu_sum, system_cpu_used, total_cores, denominator)

    if per_core_floor and denominator != "host_capacity":
        b_cpu = _finite_or_zero(bucket_cpu_sum)
        s_cpu = _finite_or_zero(system_cpu_used)
        cores = max(1, int(total_cores))
        if s_cpu > 0.1 and b_cpu > 0.0 and cores > 1:
            eff_procs = max(1, min(cores, int(matched_proc_count or 1)))
            per_proc_avg_cpu = b_cpu / eff_procs
            single_core_pct = max(_finite_or_zero(max_proc_cpu), per_proc_avg_cpu)
            if eff_procs == 1:
                single_core_pct = max(single_core_pct, b_cpu)
            attr = max(attr, single_core_pct / 100.0)
            attr = min(1.0, max(0.0, round(attr, 4)))

    return attr


def compute_ram_attribution(
    bucket_rss_mb: float,
    system_rss_used_mb: float,
    denominator: str = "used_memory",
) -> float:
    """Calculates RAM Resource Attribution Score via Rust PyO3 (with pure-Python fallback)."""
    rk = get_rust_kernel()
    if rk is not None:
        return float(
            rk.compute_ram_attribution_rs(
                float(bucket_rss_mb),
                float(system_rss_used_mb),
                str(denominator),
            )
        )
    return compute_ram_attribution_py(bucket_rss_mb, system_rss_used_mb, denominator)


def compute_evidence_score(matched_proc_count: int, bucket: str) -> float:
    """Calculates process identity evidence score via Rust PyO3 (with pure-Python fallback)."""
    rk = get_rust_kernel()
    if rk is not None:
        return float(rk.compute_evidence_score_rs(int(matched_proc_count), str(bucket)))
    return compute_evidence_score_py(matched_proc_count, bucket)


def compute_persistence_ratio_py(
    active_cycles: int,
    window_size: int = getattr(config, "PERSISTENCE_WINDOW", 8),
) -> float:
    """Pure-Python reference implementation of rolling persistence ratio."""
    try:
        ac = float(active_cycles)
        ws = float(window_size)
    except (TypeError, ValueError):
        return 0.0
    if not math.isfinite(ac) or not math.isfinite(ws) or ws <= 0.0 or ac <= 0.0:
        return 0.0
    ratio = ac / ws
    return min(1.0, max(0.0, round(ratio, 4)))


def compute_persistence_ratio(
    active_cycles: int,
    window_size: int = getattr(config, "PERSISTENCE_WINDOW", 8),
) -> float:
    """Calculates rolling persistence ratio via Rust PyO3 (with pure-Python fallback)."""
    rk = get_rust_kernel()
    if rk is not None and hasattr(rk, "compute_persistence_ratio_rs"):
        return float(rk.compute_persistence_ratio_rs(int(active_cycles), int(window_size)))
    return compute_persistence_ratio_py(active_cycles, window_size)


def compute_workload_score(
    cpu_attr: float,
    ram_attr: float,
    evidence_score: float,
    persistence_ratio: float = 1.0 / 8.0,
    weights: dict | None = None,
) -> float:
    """Calculates multi-dimensional Workload Dominance Score via Rust PyO3 (with pure-Python fallback)."""
    if weights is None:
        w_cpu = float(getattr(config, "RULE_SCORE_WEIGHT_CPU", 0.55))
        w_ram = float(getattr(config, "RULE_SCORE_WEIGHT_RAM", 0.20))
        w_ev = float(getattr(config, "RULE_SCORE_WEIGHT_EVIDENCE", 0.15))
        w_pers = float(getattr(config, "RULE_SCORE_WEIGHT_PERSISTENCE", 0.10))
    else:
        w_cpu = float(weights["cpu"])
        w_ram = float(weights["ram"])
        w_ev = float(weights["evidence"])
        w_pers = float(weights["persistence"])

    rk = get_rust_kernel()
    if rk is not None:
        return float(
            rk.compute_workload_score_rs(
                float(cpu_attr),
                float(ram_attr),
                float(evidence_score),
                float(persistence_ratio),
                w_cpu,
                w_ram,
                w_ev,
                w_pers,
            )
        )
    return compute_workload_score_py(cpu_attr, ram_attr, evidence_score, persistence_ratio, weights)


if __name__ == "__main__":
    assert compute_cpu_attribution(60.0, 80.0, total_cores=1) == 0.75
    assert compute_cpu_attribution(60.0, 80.0, total_cores=16) == round((60.0 / 16.0) / 80.0, 4)
    assert compute_cpu_attribution(0.0, 0.0) == 0.0
    assert compute_cpu_attribution(100.0, 80.0, total_cores=1) == 1.0
    assert compute_ram_attribution(2000.0, 8000.0) == 0.25
    assert compute_evidence_score(3, "COMPILATION") == 3.0
    assert compute_workload_score(0.0, 0.0, 0.0, 1.0) == 0.0
    score = compute_workload_score(0.75, 0.25, 3.0, 1.0)
    assert 0.0 <= score <= 1.0
    print(f"[✔] attribution math tests passed successfully (sample score: {score}).")
