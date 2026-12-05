#!/usr/bin/env python3
"""
new_dataset.py — FocusOS 7-Class Hardware-Agnostic Dataset Synthesizer
======================================================================
Generates all 7 unified FocusOS workload classes:
  IDLE, CODING, COMPILATION, GAMING, VIDEO_CALL, BROWSING, MEDIA_PROCESSING
across 3 hardware tiers (1=16-core, 2=8-core, 3=4-core) with overlapping
continuous baselines and all 22 feature formulas aligned with live `layer1_sys`
units (including PSI `some avg10` percentages, `net_variance` in `(MB/s)^2`,
and `thread_count_mean` matching `layer1_sys.num_threads`).
"""

import csv
import os
import random

SEED = 42

ROWS_PER_CLASS = 600  # 200 rows per hardware tier x 3 tiers (4,200 total rows)
OUTPUT_FILE = "focusos_training_data_v5.csv"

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

LABEL_COLUMN = "workload_label"


def clamp_pct(v: float) -> float:
    return max(0.0, min(100.0, v))


def clamp_nn(v: float) -> float:
    return max(0.0, v)


def clamp_unit(v: float) -> float:
    return max(0.0, min(1.0, v))


def s(rng: random.Random, mu: float, sigma: float) -> float:
    return rng.gauss(mu, sigma)


def b(rng: random.Random, p: float) -> int:
    return 1 if rng.random() < p else 0


def noisy_continuous_base(rng: random.Random, hw_tier: int) -> tuple[int, float, float]:
    """Overlapping host baselines across Tier 1 (16-core), Tier 2 (8-core), Tier 3 (4-core).

    `threads` matches live `layer1_sys.num_threads` (total host OS threads >= total_processes).
    `load` matches live `load_avg_1 / cpu_cores`.
    """
    if hw_tier == 1:
        procs = clamp_nn(s(rng, 465.0, 28.0))
        threads = clamp_nn(procs * s(rng, 2.65, 0.25))
        load = clamp_nn(s(rng, 0.12, 0.05))
    elif hw_tier == 2:
        procs = clamp_nn(s(rng, 445.0, 28.0))
        threads = clamp_nn(procs * s(rng, 2.55, 0.25))
        load = clamp_nn(s(rng, 0.20, 0.07))
    else:
        procs = clamp_nn(s(rng, 425.0, 28.0))
        threads = clamp_nn(procs * s(rng, 2.45, 0.25))
        load = clamp_nn(s(rng, 0.30, 0.09))

    return int(round(procs)), round(threads, 4), round(load, 4)


def generate_idle(rng: random.Random, hw_tier: int) -> list:
    procs, threads, load = noisy_continuous_base(rng, hw_tier)
    cpu = clamp_pct(s(rng, 3.2, 1.4))
    return [
        round(cpu, 4),
        round(clamp_pct(cpu + clamp_nn(s(rng, 2.5, 1.0))), 4),
        round(clamp_nn(s(rng, 1.2, 0.6)), 4),          # cpu_variance
        round(clamp_pct(s(rng, 29.0, 6.0)), 4),        # ram_mean
        round(s(rng, 0.0, 0.15), 4),                   # ram_growth_rate
        round(clamp_pct(s(rng, 2.5, 1.5)), 4),         # swap_percent
        round(clamp_nn(s(rng, 0.003, 0.002)), 4),      # network_mean (MB/s)
        round(clamp_unit(s(rng, 0.03, 0.01)), 4),      # network_symmetry
        round(clamp_nn(s(rng, 0.0002, 0.0002)), 4),    # net_variance ((MB/s)^2)
        round(clamp_nn(s(rng, 0.10, 0.04)), 4),        # udp_tcp_ratio
        round(clamp_nn(s(rng, 0.30, 0.20)), 4),        # disk_io_mean (MB/s)
        procs,
        round(threads, 4),
        round(load, 4),
        round(clamp_nn(s(rng, 140.0, 35.0)), 4),       # ctx_switches_per_core
        round(clamp_nn(s(rng, 2.8, 0.6)), 4),          # cpu_user_system_ratio
        round(clamp_pct(s(rng, 0.02, 0.03)), 4),       # psi_cpu_some
        round(clamp_pct(s(rng, 0.00, 0.01)), 4),       # psi_mem_some
        round(clamp_pct(s(rng, 0.02, 0.03)), 4),       # psi_io_some
        b(rng, 0.03),
        b(rng, 0.05),
        0,
    ]


def generate_coding(rng: random.Random, hw_tier: int) -> list:
    procs, threads, load = noisy_continuous_base(rng, hw_tier)
    cpu_mu = 13.0 if hw_tier == 1 else (19.0 if hw_tier == 2 else 26.0)
    cpu = clamp_pct(s(rng, cpu_mu, 4.5))
    return [
        round(cpu, 4),
        round(clamp_pct(cpu + clamp_nn(s(rng, 16.0, 5.0))), 4),
        round(clamp_nn(s(rng, 22.0, 5.0)), 4),         # cpu_variance: spiky LSP/typecheck bursts
        round(clamp_pct(s(rng, 40.0, 6.5)), 4),        # ram_mean
        round(s(rng, 0.45, 0.30), 4),                  # ram_growth_rate
        round(clamp_pct(s(rng, 5.0, 2.0)), 4),         # swap_percent
        round(clamp_nn(s(rng, 0.015, 0.008)), 4),      # network_mean (MB/s)
        round(clamp_unit(s(rng, 0.03, 0.015)), 4),     # network_symmetry
        round(clamp_nn(s(rng, 0.004, 0.003)), 4),      # net_variance ((MB/s)^2)
        round(clamp_nn(s(rng, 0.10, 0.03)), 4),        # udp_tcp_ratio
        round(clamp_nn(s(rng, 1.6, 0.7)), 4),          # disk_io_mean (MB/s)
        procs + int(clamp_nn(s(rng, 8.0, 3.0))),
        round(threads + clamp_nn(s(rng, 65.0, 20.0)), 4),
        round(load + clamp_nn(s(rng, 0.25, 0.08)), 4),
        round(clamp_nn(s(rng, 480.0, 70.0)), 4),
        round(clamp_nn(s(rng, 4.2, 0.8)), 4),
        round(clamp_pct(s(rng, 0.40, 0.20)), 4),       # psi_cpu_some
        round(clamp_pct(s(rng, 0.05, 0.03)), 4),       # psi_mem_some
        round(clamp_pct(s(rng, 0.40, 0.20)), 4),       # psi_io_some
        b(rng, 0.97),
        b(rng, 0.68),
        b(rng, 0.04),
    ]


def generate_compilation(rng: random.Random, hw_tier: int) -> list:
    procs, threads, load = noisy_continuous_base(rng, hw_tier)
    cpu_mu = 32.0 if hw_tier == 1 else (62.0 if hw_tier == 2 else 88.0)
    cpu = clamp_pct(s(rng, cpu_mu, 7.0))
    return [
        round(cpu, 4),
        round(clamp_pct(cpu + clamp_nn(s(rng, 12.0, 4.0))), 4),
        round(clamp_nn(s(rng, 11.0, 3.5)), 4),         # cpu_variance
        round(clamp_pct(s(rng, 56.0, 8.0)), 4),        # ram_mean
        round(s(rng, 3.8, 1.4), 4),                    # ram_growth_rate
        round(clamp_pct(s(rng, 9.0, 3.0)), 4),         # swap_percent
        round(clamp_nn(s(rng, 0.008, 0.005)), 4),      # network_mean (MB/s)
        round(clamp_unit(s(rng, 0.03, 0.01)), 4),      # network_symmetry
        round(clamp_nn(s(rng, 0.001, 0.001)), 4),      # net_variance ((MB/s)^2)
        round(clamp_nn(s(rng, 0.06, 0.02)), 4),        # udp_tcp_ratio
        round(clamp_nn(s(rng, 6.5, 2.4)), 4),          # disk_io_mean (MB/s)
        procs + int(clamp_nn(s(rng, 18.0, 5.0))),
        round(threads + clamp_nn(s(rng, 95.0, 25.0)), 4),
        round(load + clamp_nn(s(rng, 1.15, 0.25)), 4),
        round(clamp_nn(s(rng, 2150.0, 350.0)), 4),
        round(clamp_nn(s(rng, 7.3, 1.4)), 4),
        round(clamp_pct(s(rng, 16.5, 5.0)), 4),        # psi_cpu_some
        round(clamp_pct(s(rng, 1.8, 0.7)), 4),         # psi_mem_some
        round(clamp_pct(s(rng, 8.5, 3.0)), 4),         # psi_io_some
        b(rng, 0.85),
        b(rng, 0.15),
        b(rng, 0.97),                                  # compiler_active primary signal
    ]


def generate_gaming(rng: random.Random, hw_tier: int) -> list:
    procs, threads, load = noisy_continuous_base(rng, hw_tier)
    cpu_mu = 48.0 if hw_tier == 1 else (66.0 if hw_tier == 2 else 80.0)
    cpu = clamp_pct(s(rng, cpu_mu, 7.0))
    return [
        round(cpu, 4),
        round(clamp_pct(cpu + clamp_nn(s(rng, 9.0, 3.0))), 4),
        round(clamp_nn(s(rng, 3.0, 1.0)), 4),          # cpu_variance: steady render loop
        round(clamp_pct(s(rng, 68.0, 6.0)), 4),        # ram_mean
        round(s(rng, 0.10, 0.25), 4),                  # ram_growth_rate
        round(clamp_pct(s(rng, 8.0, 2.5)), 4),         # swap_percent
        round(clamp_nn(s(rng, 0.12, 0.04)), 4),        # network_mean (MB/s)
        round(clamp_unit(s(rng, 0.36, 0.07)), 4),      # network_symmetry
        round(clamp_nn(s(rng, 0.008, 0.004)), 4),      # net_variance ((MB/s)^2)
        round(clamp_nn(s(rng, 0.46, 0.08)), 4),        # udp_tcp_ratio: elevated UDP game state
        round(clamp_nn(s(rng, 2.0, 0.8)), 4),          # disk_io_mean (MB/s)
        procs + int(clamp_nn(s(rng, 6.0, 3.0))),
        round(threads + clamp_nn(s(rng, 115.0, 25.0)), 4),
        round(load + clamp_nn(s(rng, 0.65, 0.15)), 4),
        round(clamp_nn(s(rng, 1650.0, 220.0)), 4),
        round(clamp_nn(s(rng, 5.4, 0.9)), 4),
        round(clamp_pct(s(rng, 5.8, 1.8)), 4),         # psi_cpu_some
        round(clamp_pct(s(rng, 0.45, 0.20)), 4),       # psi_mem_some
        round(clamp_pct(s(rng, 0.85, 0.35)), 4),       # psi_io_some
        b(rng, 0.02),
        b(rng, 0.06),
        0,
    ]


def generate_video_call(rng: random.Random, hw_tier: int) -> list:
    procs, threads, load = noisy_continuous_base(rng, hw_tier)
    cpu_mu = 14.0 if hw_tier == 1 else (23.0 if hw_tier == 2 else 32.0)
    cpu = clamp_pct(s(rng, cpu_mu, 4.0))
    return [
        round(cpu, 4),
        round(clamp_pct(cpu + clamp_nn(s(rng, 11.0, 3.0))), 4),
        round(clamp_nn(s(rng, 9.5, 2.5)), 4),          # cpu_variance: moderate
        round(clamp_pct(s(rng, 46.0, 5.5)), 4),        # ram_mean
        round(s(rng, 0.85, 0.55), 4),                  # ram_growth_rate
        round(clamp_pct(s(rng, 6.5, 2.0)), 4),         # swap_percent
        round(clamp_nn(s(rng, 0.38, 0.08)), 4),        # network_mean (MB/s): ~3 Mbps WebRTC
        round(clamp_unit(s(rng, 0.74, 0.08)), 4),      # network_symmetry: HIGH bidirectional RTP
        round(clamp_nn(s(rng, 0.012, 0.005)), 4),      # net_variance ((MB/s)^2): LOW steady RTP
        round(clamp_nn(s(rng, 0.82, 0.11)), 4),        # udp_tcp_ratio: HIGH UDP sockets
        round(clamp_nn(s(rng, 0.9, 0.4)), 4),          # disk_io_mean (MB/s)
        procs + int(clamp_nn(s(rng, 10.0, 4.0))),
        round(threads + clamp_nn(s(rng, 85.0, 20.0)), 4),
        round(load + clamp_nn(s(rng, 0.32, 0.08)), 4),
        round(clamp_nn(s(rng, 840.0, 110.0)), 4),
        round(clamp_nn(s(rng, 2.2, 0.4)), 4),          # lower user/sys ratio (audio + socket syscalls)
        round(clamp_pct(s(rng, 1.2, 0.4)), 4),         # psi_cpu_some
        round(clamp_pct(s(rng, 0.15, 0.07)), 4),       # psi_mem_some
        round(clamp_pct(s(rng, 0.22, 0.09)), 4),       # psi_io_some
        b(rng, 0.08),
        b(rng, 0.78),                                  # browser WebRTC or native client
        0,
    ]


def generate_browsing(rng: random.Random, hw_tier: int) -> list:
    procs, threads, load = noisy_continuous_base(rng, hw_tier)
    cpu_mu = 11.0 if hw_tier == 1 else (19.0 if hw_tier == 2 else 26.0)
    cpu = clamp_pct(s(rng, cpu_mu, 4.0))
    return [
        round(cpu, 4),
        round(clamp_pct(cpu + clamp_nn(s(rng, 17.0, 5.0))), 4),
        round(clamp_nn(s(rng, 24.5, 5.0)), 4),         # cpu_variance: high spiky page loads
        round(clamp_pct(s(rng, 44.0, 5.5)), 4),        # ram_mean
        round(s(rng, 2.5, 1.3), 4),                    # ram_growth_rate
        round(clamp_pct(s(rng, 8.0, 2.0)), 4),         # swap_percent
        round(clamp_nn(s(rng, 0.46, 0.16)), 4),        # network_mean (MB/s): bursty HTTP fetches
        round(clamp_unit(s(rng, 0.04, 0.02)), 4),      # network_symmetry: LOW download-heavy
        round(clamp_nn(s(rng, 0.65, 0.22)), 4),        # net_variance ((MB/s)^2): HIGH burstiness
        round(clamp_nn(s(rng, 0.13, 0.04)), 4),        # udp_tcp_ratio: low (mostly TCP/HTTPS)
        round(clamp_nn(s(rng, 1.8, 0.6)), 4),          # disk_io_mean (MB/s)
        procs + int(clamp_nn(s(rng, 14.0, 4.0))),
        round(threads + clamp_nn(s(rng, 95.0, 25.0)), 4),
        round(load + clamp_nn(s(rng, 0.28, 0.09)), 4),
        round(clamp_nn(s(rng, 530.0, 75.0)), 4),
        round(clamp_nn(s(rng, 4.1, 0.6)), 4),
        round(clamp_pct(s(rng, 0.85, 0.30)), 4),       # psi_cpu_some
        round(clamp_pct(s(rng, 0.25, 0.09)), 4),       # psi_mem_some
        round(clamp_pct(s(rng, 0.75, 0.30)), 4),       # psi_io_some
        b(rng, 0.06),
        b(rng, 0.98),                                  # browser_active primary indicator
        0,
    ]


def generate_media_processing(rng: random.Random, hw_tier: int) -> list:
    """ffmpeg / handbrake / blender / kdenlive / obs media encoding & rendering."""
    procs, threads, load = noisy_continuous_base(rng, hw_tier)
    cpu_mu = 62.0 if hw_tier == 1 else (78.0 if hw_tier == 2 else 91.0)
    cpu = clamp_pct(s(rng, cpu_mu, 6.0))
    return [
        round(cpu, 4),
        round(clamp_pct(cpu + clamp_nn(s(rng, 7.0, 2.5))), 4),
        round(clamp_nn(s(rng, 4.5, 1.5)), 4),          # cpu_variance: sustained codec worker pool
        round(clamp_pct(s(rng, 62.0, 7.0)), 4),        # ram_mean
        round(s(rng, 1.5, 0.8), 4),                    # ram_growth_rate
        round(clamp_pct(s(rng, 9.0, 3.0)), 4),         # swap_percent
        round(clamp_nn(s(rng, 0.012, 0.008)), 4),      # network_mean (MB/s): local media I/O
        round(clamp_unit(s(rng, 0.03, 0.01)), 4),      # network_symmetry: near-idle network
        round(clamp_nn(s(rng, 0.001, 0.001)), 4),      # net_variance ((MB/s)^2)
        round(clamp_nn(s(rng, 0.08, 0.03)), 4),        # udp_tcp_ratio: low UDP (distinguishes from GAMING)
        round(clamp_nn(s(rng, 24.0, 6.5)), 4),         # disk_io_mean (MB/s): heavy demux + encode write
        procs + int(clamp_nn(s(rng, 5.0, 2.0))),
        round(threads + clamp_nn(s(rng, 145.0, 30.0)), 4),
        round(load + clamp_nn(s(rng, 1.35, 0.25)), 4),
        round(clamp_nn(s(rng, 1350.0, 220.0)), 4),
        round(clamp_nn(s(rng, 9.4, 1.5)), 4),          # high user/sys ratio (SIMD user-space codecs)
        round(clamp_pct(s(rng, 14.0, 4.0)), 4),        # psi_cpu_some
        round(clamp_pct(s(rng, 1.2, 0.5)), 4),         # psi_mem_some
        round(clamp_pct(s(rng, 18.0, 4.5)), 4),        # psi_io_some: sustained media I/O pressure
        b(rng, 0.04),
        b(rng, 0.12),
        0,                                             # compiler_active=0 (distinguishes from COMPILATION)
    ]


CLASS_GENERATORS = [
    ("IDLE",             generate_idle),
    ("CODING",           generate_coding),
    ("COMPILATION",      generate_compilation),
    ("GAMING",           generate_gaming),
    ("VIDEO_CALL",       generate_video_call),
    ("BROWSING",         generate_browsing),
    ("MEDIA_PROCESSING", generate_media_processing),
]


def generate_dataset(output_path: str | None = None, seed: int = SEED) -> str:
    rng = random.Random(seed)
    all_rows = []
    for label, gen_fn in CLASS_GENERATORS:
        for hw_tier in (1, 2, 3):
            for _ in range(ROWS_PER_CLASS // 3):
                row = gen_fn(rng, hw_tier)
                row.append(label)
                all_rows.append(row)

    rng.shuffle(all_rows)
    header = FEATURE_COLUMNS + [LABEL_COLUMN]
    target_path = output_path or os.path.join(
        os.path.dirname(os.path.abspath(__file__)), OUTPUT_FILE
    )
    with open(target_path, "w", newline="") as fh:
        writer = csv.writer(fh)
        writer.writerow(header)
        writer.writerows(all_rows)
    return target_path


def main():
    print("\n  FocusOS Dataset Generator v5 (7-Class Hardware-Agnostic Calibration)")
    print("  " + "─" * 68)
    path = generate_dataset()
    print(
        f"  Generated {ROWS_PER_CLASS * len(CLASS_GENERATORS)} rows across "
        f"{len(CLASS_GENERATORS)} classes & 3 Hardware Tiers → {path}\n"
    )


if __name__ == "__main__":
    main()
