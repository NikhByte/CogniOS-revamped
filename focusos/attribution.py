"""Math functions for resource attribution and workload scoring (Rust PyO3 + pure-Python fallback)."""

from __future__ import annotations

import os
import sys

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import config
from focusos.kernel import get_rust_kernel


def compute_cpu_attribution_py(
    bucket_cpu_sum: float,
    system_cpu_used: float,
    total_cores: int = 1,
    denominator: str = "active_load",
) -> float:
    """Pure-Python reference implementation of CPU Resource Attribution Score."""
    if system_cpu_used <= 0.1 or bucket_cpu_sum <= 0.0:
        return 0.0

    cores = max(1, int(total_cores))
    bucket_norm_cpu = float(bucket_cpu_sum) / cores

    if denominator == "host_capacity":
        attr = bucket_norm_cpu / 100.0
    else:
        attr = bucket_norm_cpu / max(float(system_cpu_used), 0.1)

    return min(1.0, max(0.0, round(attr, 4)))


def compute_ram_attribution_py(
    bucket_rss_mb: float,
    system_rss_used_mb: float,
    denominator: str = "used_memory",
) -> float:
    """Pure-Python reference implementation of RAM Resource Attribution Score."""
    if system_rss_used_mb <= 1.0 or bucket_rss_mb <= 0.0:
        return 0.0

    attr = float(bucket_rss_mb) / float(system_rss_used_mb)
    return min(1.0, max(0.0, round(attr, 4)))


def compute_evidence_score_py(matched_proc_count: int, bucket: str) -> float:
    """Pure-Python reference implementation of process identity evidence score."""
    if matched_proc_count <= 0:
        return 0.0

    weight = (
        1.0
        if bucket == "COMPILATION"
        else (0.9 if bucket == "GAMING" else (0.7 if bucket in ("CODING", "BROWSING") else 0.6))
    )

    score = int(matched_proc_count) * weight
    return round(score, 2)


def compute_workload_score_py(
    cpu_attr: float,
    ram_attr: float,
    evidence_score: float,
    persistence_ratio: float = 1.0,
    weights: dict | None = None,
) -> float:
    """Pure-Python reference implementation of multi-dimensional Workload Dominance Score."""
    if cpu_attr <= 0.0 and ram_attr <= 0.0 and evidence_score <= 0.0:
        return 0.0

    if weights is None:
        weights = {
            "cpu": float(getattr(config, "RULE_SCORE_WEIGHT_CPU", 0.55)),
            "ram": float(getattr(config, "RULE_SCORE_WEIGHT_RAM", 0.20)),
            "evidence": float(getattr(config, "RULE_SCORE_WEIGHT_EVIDENCE", 0.15)),
            "persistence": float(getattr(config, "RULE_SCORE_WEIGHT_PERSISTENCE", 0.10)),
        }

    norm_evidence = min(1.0, float(evidence_score) / 3.0)

    score = (
        float(weights["cpu"]) * float(cpu_attr)
        + float(weights["ram"]) * float(ram_attr)
        + float(weights["evidence"]) * norm_evidence
        + float(weights["persistence"]) * min(1.0, max(0.0, float(persistence_ratio)))
    )

    return round(score, 4)


def compute_cpu_attribution(
    bucket_cpu_sum: float,
    system_cpu_used: float,
    total_cores: int = 1,
    denominator: str = "active_load",
) -> float:
    """Calculates CPU Resource Attribution Score via Rust PyO3 (with pure-Python fallback)."""
    rk = get_rust_kernel()
    if rk is not None:
        return float(
            rk.compute_cpu_attribution_rs(
                float(bucket_cpu_sum),
                float(system_cpu_used),
                int(total_cores),
                str(denominator),
            )
        )
    return compute_cpu_attribution_py(bucket_cpu_sum, system_cpu_used, total_cores, denominator)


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
    if window_size <= 0 or active_cycles <= 0:
        return 0.0
    ratio = float(active_cycles) / float(window_size)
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
    persistence_ratio: float = 1.0,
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
