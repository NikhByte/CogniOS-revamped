use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::PyDict;

mod os_doctor_core;
mod proc_scanner;
mod telemetry;

const FOCUSOS_KERNEL_API_VERSION: u32 = 4;

#[inline]
pub(crate) fn round_places(val: f64, decimals: i32) -> f64 {
    if !val.is_finite() {
        return 0.0;
    }
    let factor = 10_f64.powi(decimals);
    let scaled = val * factor;
    if (scaled - scaled.floor() - 0.5).abs() > 1e-7 {
        return scaled.round_ties_even() / factor;
    }
    format!("{:.*}", decimals.max(0) as usize, val)
        .parse::<f64>()
        .unwrap_or_else(|_| scaled.round_ties_even() / factor)
}

const OSD_PROC_MASK: [bool; 24] = [
    true,  // 0: nr_running_per_core
    true,  // 1: involuntary_context_switch_rate
    true,  // 2: uninterruptible_d_state_count
    false, // 3: cpu_usage_percent
    false, // 4: cpu_usage_percent_gradient
    true,  // 5: cpu_iowait_time
    true,  // 6: cpu_psi_some_avg10
    false, // 7: memory_percent
    false, // 8: memory_percent_gradient
    true,  // 9: memory_psi_full_avg10
    true,  // 10: direct_reclaim_rate
    true,  // 11: major_page_fault_rate
    true,  // 12: swap_out_rate
    false, // 13: disk_read_mb_s
    false, // 14: disk_write_mb_s
    false, // 15: io_latency
    true,  // 16: io_psi_some_avg10
    true,  // 17: io_psi_full_avg10
    true,  // 18: open_fds_gradient
    false, // 19: thread_count_gradient
    false, // 20: zombie_process_count
    false, // 21: cpu_frequency_deviation
    false, // 22: thermal_throttling_events
    true,  // 23: tcp_retrans_rate
];

fn engineer_os_doctor_sys_core(
    latest_19: &[f64],
    latest_grad_4: &[f64],
    prev_grad_4: &[f64],
    gap: f64,
    cpu_freq_tail: &[f64],
    coerce_nulls: bool,
) -> [f64; 24] {
    let valid_gap = gap.is_finite() && gap > 0.0;
    let grad = |idx: usize| -> f64 {
        if valid_gap && idx < latest_grad_4.len() && idx < prev_grad_4.len() {
            (latest_grad_4[idx] - prev_grad_4[idx]) / gap
        } else {
            f64::NAN
        }
    };
    let latest = |idx: usize| -> f64 {
        latest_19.get(idx).copied().unwrap_or(f64::NAN)
    };

    let mut freq_sum = 0.0_f64;
    let mut freq_cnt = 0usize;
    let last_freq = cpu_freq_tail.last().copied().unwrap_or(f64::NAN);
    for &v in cpu_freq_tail {
        if v.is_finite() {
            freq_sum += v;
            freq_cnt += 1;
        }
    }
    let freq_dev = if freq_cnt > 0 && last_freq.is_finite() {
        last_freq - (freq_sum / (freq_cnt as f64))
    } else {
        f64::NAN
    };

    let raw = [
        latest(0),
        latest(1),
        latest(2),
        latest(3),
        grad(0),
        latest(4),
        latest(5),
        latest(6),
        grad(1),
        latest(7),
        latest(8),
        latest(9),
        latest(10),
        latest(11),
        latest(12),
        latest(13),
        latest(14),
        latest(15),
        grad(2),
        grad(3),
        latest(16),
        freq_dev,
        latest(17),
        latest(18),
    ];

    let mut out = [0.0_f64; 24];
    for i in 0..24 {
        let v = raw[i];
        out[i] = if v.is_finite() {
            round_places(v, 4)
        } else if coerce_nulls || !OSD_PROC_MASK[i] {
            0.0
        } else {
            f64::NAN
        };
    }
    out
}

#[pyfunction]
#[pyo3(signature = (latest_19, latest_grad_4, prev_grad_4, gap, cpu_freq_tail, coerce_nulls=true))]
pub fn engineer_os_doctor_sys_rs(
    py: Python<'_>,
    latest_19: Vec<f64>,
    latest_grad_4: Vec<f64>,
    prev_grad_4: Vec<f64>,
    gap: f64,
    cpu_freq_tail: Vec<f64>,
    coerce_nulls: bool,
) -> PyResult<Vec<f64>> {
    if latest_19.len() != 19 || latest_grad_4.len() != 4 || prev_grad_4.len() != 4 {
        return Err(PyValueError::new_err(
            "engineer_os_doctor_sys_rs requires latest_19(19), latest_grad_4(4), prev_grad_4(4)",
        ));
    }
    let vec24 = py.allow_threads(|| {
        engineer_os_doctor_sys_core(
            &latest_19,
            &latest_grad_4,
            &prev_grad_4,
            gap,
            &cpu_freq_tail,
            coerce_nulls,
        )
        .to_vec()
    });
    Ok(vec24)
}

#[inline]
fn np_round_places(val: f64, factor: f64) -> f64 {
    if val.is_finite() {
        (val * factor).round_ties_even() / factor
    } else {
        val
    }
}

const BB_WARMUP_MIN_SAMPLES: usize = 120;

fn bb_slice_std(slice: &[f64]) -> (f64, f64, usize) {
    let mut sum = 0.0_f64;
    let mut cnt = 0usize;
    for &v in slice {
        if !v.is_nan() {
            sum += v;
            cnt += 1;
        }
    }
    if cnt == 0 {
        return (0.0, 0.0, 0);
    }
    let m = sum / (cnt as f64);
    let mut sq = 0.0_f64;
    for &v in slice {
        if !v.is_nan() {
            let d = v - m;
            sq += d * d;
        }
    }
    (m, (sq / (cnt as f64)).sqrt(), cnt)
}

fn bb_compute_baseline(
    raw: &[f64],
    n_base: usize,
    std_floor: f64,
    warmup_floor: f64,
    fill_with_mean: bool,
) -> (f64, f64, Vec<f64>) {
    let is_warmup = raw.len() < BB_WARMUP_MIN_SAMPLES;
    let eff_floor = if is_warmup { std_floor.max(warmup_floor) } else { std_floor };
    let base_len = raw.len().min(n_base);
    let (base_m, base_std, base_cnt) = bb_slice_std(&raw[..base_len]);
    let (all_m, all_std, all_cnt) = if base_cnt == 0 || is_warmup {
        bb_slice_std(raw)
    } else {
        (0.0, 0.0, 0)
    };
    let mean = if base_cnt > 0 { base_m } else { all_m };
    let std = if is_warmup && all_cnt >= 2 {
        base_std.max(all_std).max(eff_floor)
    } else {
        base_std.max(eff_floor)
    };
    let fill_val = if fill_with_mean { mean } else { 0.0 };
    let vals = raw.iter().map(|&v| if v.is_nan() { fill_val } else { v }).collect();
    (mean, std, vals)
}

fn bb_median_dt(ts: &[f64]) -> f64 {
    let n = ts.len();
    if n < 2 {
        return 1.0;
    }
    let mut pos_diffs: Vec<f64> = Vec::with_capacity(n - 1);
    for i in 1..n {
        let d = ts[i] - ts[i - 1];
        if d > 0.0 {
            pos_diffs.push(d);
        }
    }
    if pos_diffs.is_empty() {
        return 1.0;
    }
    pos_diffs.sort_by(|a, b| a.total_cmp(b));
    let m = pos_diffs.len();
    let med = if m % 2 == 1 {
        pos_diffs[m / 2]
    } else {
        0.5 * (pos_diffs[m / 2 - 1] + pos_diffs[m / 2])
    };
    med.clamp(0.0, 5.0)
}

fn bb_sustained_indices(
    cond: &[bool],
    ts: &[f64],
    vals: &[f64],
    sustained_sec: f64,
    sustained_ratio: f64,
    min_elapsed: f64,
) -> Vec<(usize, f64)> {
    let n = cond.len();
    if n == 0 || !cond.iter().any(|&c| c) {
        return Vec::new();
    }
    let mut out = Vec::new();
    if sustained_sec <= 0.0 {
        let mut prev_val = vals[0];
        for i in 0..n {
            if i > 0 && cond[i] && !cond[i - 1] {
                prev_val = vals[i - 1];
            }
            if cond[i] {
                out.push((i, prev_val));
            }
        }
        return out;
    }

    let mut prefix: Vec<i64> = Vec::with_capacity(n + 1);
    prefix.push(0);
    let mut acc = 0_i64;
    for &c in cond {
        if c {
            acc += 1;
        }
        prefix.push(acc);
    }

    let mut prev_val = vals[0];
    let t0 = ts[0];
    for i in 0..n {
        if i > 0 && cond[i] && !cond[i - 1] {
            prev_val = vals[i - 1];
        }
        if !cond[i] || (ts[i] - t0) < min_elapsed {
            continue;
        }
        let target = ts[i] - sustained_sec;
        let left_idx = ts.partition_point(|&x| x <= target);
        let right_idx = i + 1;
        let win_cnt = (right_idx - left_idx).max(1) as f64;
        let true_cnt = (prefix[right_idx] - prefix[left_idx]) as f64;
        if (true_cnt / win_cnt) >= sustained_ratio - 1e-9 {
            out.push((i, prev_val));
        }
    }
    out
}

#[pyfunction]
#[allow(clippy::too_many_arguments)]
pub fn blackbox_analyze_metrics_rs<'py>(
    py: Python<'py>,
    n_rows: usize,
    packed_f64: &[u8],
    series_limit: usize,
    z_threshold: f64,
    slope_threshold: f64,
    sustained_sec: f64,
    sustained_ratio: f64,
    trend_window: f64,
    cpu_critical: f64,
    mem_critical: f64,
    zombie_limit: f64,
    temp_critical: f64,
    swap_critical: f64,
) -> PyResult<Bound<'py, PyDict>> {
    // 8 rows * n_rows * 8 bytes: ts, cpu, mem, disk, swap, proc, zombie, temp
    let expected = n_rows
        .checked_mul(8)
        .and_then(|v| v.checked_mul(8))
        .ok_or_else(|| PyValueError::new_err("blackbox buffer overflow"))?;
    if packed_f64.len() != expected {
        return Err(PyValueError::new_err("blackbox buffer length mismatch"));
    }
    if n_rows == 0 {
        let dict = PyDict::new(py);
        dict.set_item("total_rows", 0usize)?;
        return Ok(dict);
    }

    let floats: Vec<f64> = packed_f64
        .chunks_exact(8)
        .map(|c| f64::from_le_bytes(c.try_into().unwrap()))
        .collect();

    let res = py.allow_threads(|| {
        let col = |k: usize| &floats[k * n_rows..(k + 1) * n_rows];
        let raw_ts = col(0);
        let raw_cpu = col(1);
        let raw_mem = col(2);
        let raw_disk = col(3);
        let raw_swap = col(4);
        let raw_proc = col(5);
        let raw_zombie = col(6);
        let raw_temp = col(7);

        let ts_owned: Vec<f64>;
        let ts: &[f64] = if raw_ts.iter().any(|v| v.is_nan()) {
            ts_owned = raw_ts
                .iter()
                .enumerate()
                .map(|(i, &v)| if v.is_nan() { i as f64 } else { v })
                .collect();
            &ts_owned
        } else {
            raw_ts
        };

        let n_base = n_rows.min(10usize.max(n_rows / 5));
        let (cpu_mean, cpu_std, cpu_vals) = bb_compute_baseline(raw_cpu, n_base, 0.5, 5.0, true);
        let (mem_mean, mem_std, mem_vals) = bb_compute_baseline(raw_mem, n_base, 0.2, 2.5, true);
        let (disk_mean, disk_std, disk_vals) = bb_compute_baseline(raw_disk, n_base, 0.5, 2.0, false);
        let (swap_mean, swap_std, swap_vals) = bb_compute_baseline(raw_swap, n_base, 0.2, 2.0, false);

        let cpu_z: Vec<f64> = cpu_vals.iter().map(|&v| (v - cpu_mean) / cpu_std).collect();
        let mem_z: Vec<f64> = mem_vals.iter().map(|&v| (v - mem_mean) / mem_std).collect();
        let disk_z: Vec<f64> = disk_vals.iter().map(|&v| (v - disk_mean) / disk_std).collect();
        let swap_z: Vec<f64> = swap_vals.iter().map(|&v| (v - swap_mean) / swap_std).collect();

        let (series_raw_cpu, series_raw_mem, series_cpu_z, series_mem_z, max_z, tail_start) =
            if n_rows >= 3 {
                let tail_n = if series_limit > 0 {
                    series_limit.max(1).min(n_rows)
                } else {
                    n_rows
                };
                let start = n_rows - tail_n;
                let sr_cpu: Vec<f64> = cpu_vals[start..].iter().map(|&v| np_round_places(v, 10.0)).collect();
                let sr_mem: Vec<f64> = mem_vals[start..].iter().map(|&v| np_round_places(v, 10.0)).collect();
                let sc_z: Vec<f64> = cpu_z[start..].iter().map(|&v| np_round_places(v, 100.0)).collect();
                let sm_z: Vec<f64> = mem_z[start..].iter().map(|&v| np_round_places(v, 100.0)).collect();
                let mz = sc_z
                    .iter()
                    .chain(sm_z.iter())
                    .fold(0.0_f64, |acc, &z| acc.max(z.abs()));
                (sr_cpu, sr_mem, sc_z, sm_z, mz, start)
            } else {
                (Vec::new(), Vec::new(), Vec::new(), Vec::new(), 0.0, n_rows)
            };

        // Compact event records: (index, type_code, current_val, prev_val, extra_slope)
        // type_code: 0=cpu_spike, 1=memory_growth, 2=memory_leak, 3=process_explosion,
        //            4=zombie_buildup, 5=io_storm, 6=swap_spike, 7=thermal_spike
        let mut raw_events: Vec<(usize, u8, f64, f64, f64)> = Vec::new();
        if n_rows >= 10 {
            let median_dt = bb_median_dt(ts);
            let min_elapsed = (sustained_sec - median_dt - 1e-6).max(0.0);

            // 1. CPU spike
            let mut cond: Vec<bool> = (0..n_rows)
                .map(|i| i > 0 && (cpu_z[i] > z_threshold || cpu_vals[i] >= cpu_critical))
                .collect();
            for (i, prev_v) in bb_sustained_indices(&cond, ts, &cpu_vals, sustained_sec, sustained_ratio, min_elapsed) {
                raw_events.push((i, 0, cpu_vals[i], prev_v, 0.0));
            }

            // 2. Memory growth
            for i in 0..n_rows {
                cond[i] = i > 0 && (mem_z[i] > z_threshold || mem_vals[i] >= mem_critical);
            }
            for (i, prev_v) in bb_sustained_indices(&cond, ts, &mem_vals, sustained_sec, sustained_ratio, min_elapsed) {
                raw_events.push((i, 1, mem_vals[i], prev_v, 0.0));
            }

            // 3. Memory leak OLS slope
            let mut t_valid = Vec::with_capacity(n_rows);
            let mut m_valid = Vec::with_capacity(n_rows);
            for i in 0..n_rows {
                if !raw_mem[i].is_nan() {
                    t_valid.push(ts[i]);
                    m_valid.push(raw_mem[i]);
                }
            }
            if t_valid.len() >= 10 {
                let win_start = if trend_window > 0.0 && (t_valid[t_valid.len() - 1] - t_valid[0]) > trend_window {
                    let s_idx = t_valid.partition_point(|&t| t < t_valid[t_valid.len() - 1] - trend_window);
                    if t_valid.len() - s_idx >= 10 { s_idx } else { 0 }
                } else {
                    0
                };
                let t_fit = &t_valid[win_start..];
                let m_fit = &m_valid[win_start..];
                let span_sec = t_fit[t_fit.len() - 1] - t_fit[0];
                if span_sec >= 9.0_f64.max(sustained_sec - 1.0) {
                    let nf = t_fit.len() as f64;
                    let t_mean = t_fit.iter().sum::<f64>() / nf;
                    let m_mean = m_fit.iter().sum::<f64>() / nf;
                    let mut denom = 0.0_f64;
                    let mut cov = 0.0_f64;
                    let mut ss_tot = 0.0_f64;
                    for j in 0..t_fit.len() {
                        let dt = t_fit[j] - t_mean;
                        let dm = m_fit[j] - m_mean;
                        denom += dt * dt;
                        cov += dt * dm;
                        ss_tot += dm * dm;
                    }
                    if denom > 0.0 {
                        let slope = cov / denom;
                        let r_sq = if ss_tot > 1e-9 { (slope * slope * denom) / ss_tot } else { 0.0 };
                        let net_climb = m_fit[m_fit.len() - 1] - m_fit[0];
                        if slope > slope_threshold && net_climb >= 1.0 && r_sq >= 0.5_f64.max(sustained_ratio - 0.1) {
                            raw_events.push((n_rows - 1, 2, m_fit[m_fit.len() - 1], m_fit[0], slope));
                        }
                    }
                }
            }

            // 4. Process explosion
            let mut pb_sum = 0.0_f64;
            let mut pb_cnt = 0usize;
            for &v in &raw_proc[..n_base] {
                if !v.is_nan() {
                    pb_sum += v;
                    pb_cnt += 1;
                }
            }
            let proc_base = if pb_cnt > 0 { pb_sum / (pb_cnt as f64) } else { 0.0 };
            let proc_vals: Vec<f64> = raw_proc.iter().map(|&v| if v.is_nan() { proc_base } else { v }).collect();
            for i in 0..n_rows {
                cond[i] = i > 0 && ((proc_vals[i] - proc_base) > 30.0 || (proc_vals[i] - proc_vals[i - 1]) > 30.0);
            }
            for (i, prev_v) in bb_sustained_indices(&cond, ts, &proc_vals, sustained_sec, sustained_ratio, min_elapsed) {
                raw_events.push((i, 3, proc_vals[i], prev_v, 0.0));
            }

            // 5. Zombie buildup
            let zombie_vals: Vec<f64> = raw_zombie.iter().map(|&v| if v.is_nan() { 0.0 } else { v }).collect();
            for i in 0..n_rows {
                cond[i] = i > 0 && zombie_vals[i] > zombie_limit;
            }
            for (i, prev_v) in bb_sustained_indices(&cond, ts, &zombie_vals, sustained_sec, sustained_ratio, min_elapsed) {
                raw_events.push((i, 4, zombie_vals[i], prev_v, 0.0));
            }

            // 6. Disk I/O storm
            for i in 0..n_rows {
                cond[i] = i > 0 && disk_z[i] > z_threshold;
            }
            for (i, prev_v) in bb_sustained_indices(&cond, ts, &disk_vals, sustained_sec, sustained_ratio, min_elapsed) {
                raw_events.push((i, 5, disk_vals[i], prev_v, 0.0));
            }

            // 7. Swap spike
            for i in 0..n_rows {
                cond[i] = i > 0 && (swap_z[i] > z_threshold || swap_vals[i] >= swap_critical);
            }
            for (i, prev_v) in bb_sustained_indices(&cond, ts, &swap_vals, sustained_sec, sustained_ratio, min_elapsed) {
                raw_events.push((i, 6, swap_vals[i], prev_v, 0.0));
            }

            // 8. Thermal spike
            if raw_temp.iter().any(|&v| !v.is_nan()) {
                for i in 0..n_rows {
                    cond[i] = i > 0 && !raw_temp[i].is_nan() && raw_temp[i] >= temp_critical;
                }
                for (i, prev_v) in bb_sustained_indices(&cond, ts, raw_temp, sustained_sec, sustained_ratio, min_elapsed) {
                    raw_events.push((i, 7, raw_temp[i], prev_v, 0.0));
                }
            }
        }

        (
            cpu_mean, cpu_std, mem_mean, mem_std, disk_mean, disk_std, swap_mean, swap_std,
            tail_start, series_raw_cpu, series_raw_mem, series_cpu_z, series_mem_z, max_z,
            raw_events,
        )
    });

    let dict = PyDict::new(py);
    dict.set_item("total_rows", n_rows)?;
    dict.set_item("cpu_baseline", round_places(res.0, 1))?;
    dict.set_item("cpu_std", res.1)?;
    dict.set_item("mem_baseline", round_places(res.2, 1))?;
    dict.set_item("mem_std", res.3)?;
    dict.set_item("disk_baseline", round_places(res.4, 1))?;
    dict.set_item("disk_std", res.5)?;
    dict.set_item("swap_baseline", round_places(res.6, 1))?;
    dict.set_item("swap_std", res.7)?;
    dict.set_item("cpu_mean_raw", res.0)?;
    dict.set_item("mem_mean_raw", res.2)?;
    dict.set_item("disk_mean_raw", res.4)?;
    dict.set_item("tail_start", res.8)?;
    dict.set_item("raw_cpu", res.9)?;
    dict.set_item("raw_mem", res.10)?;
    dict.set_item("z_scores", res.11)?;
    dict.set_item("mem_z_scores", res.12)?;
    dict.set_item("max_z", res.13)?;
    dict.set_item("raw_events", res.14)?;
    Ok(dict)
}

#[pymodule]
fn focusos_kernel(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add("FOCUSOS_KERNEL_API_VERSION", FOCUSOS_KERNEL_API_VERSION)?;
    m.add_function(wrap_pyfunction!(engineer_os_doctor_sys_rs, m)?)?;
    m.add_function(wrap_pyfunction!(blackbox_analyze_metrics_rs, m)?)?;
    m.add_function(wrap_pyfunction!(telemetry::sample_linux_layer1_rs, m)?)?;
    m.add_function(wrap_pyfunction!(telemetry::get_cached_linux_layer1_rs, m)?)?;
    m.add_function(wrap_pyfunction!(telemetry::reset_linux_layer1_state_rs, m)?)?;
    m.add_function(wrap_pyfunction!(os_doctor_core::evaluate_kernel_guardrails_rs, m)?)?;
    m.add_class::<proc_scanner::RustProcScanner>()?;
    m.add_class::<telemetry::RustLayer1Collector>()?;
    m.add_class::<os_doctor_core::RustKernelGuardrailEvaluator>()?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_os_doctor_sys_engineering() {
        let latest19 = vec![
            1.2, 250.0, 0.0, 42.5, 0.4, 1.1, 55.0, 0.0, 0.0, 0.5, 0.0, 1.5, 0.8, 0.9, 0.3, 0.0,
            0.0, 0.0, 0.1,
        ];
        let lg4 = vec![42.5, 55.0, 1250.0, 410.0];
        let pg4 = vec![40.0, 54.0, 1200.0, 405.0];
        let freq_tail = vec![2400.0, 2400.0, 2500.0];
        let vec24 = engineer_os_doctor_sys_core(&latest19, &lg4, &pg4, 2.0, &freq_tail, true);
        assert!((vec24[4] - 1.25).abs() < 1e-9);
        assert!((vec24[18] - 25.0).abs() < 1e-9);
        assert!((vec24[21] - (2500.0 - 7300.0 / 3.0)).abs() < 1e-3);
    }

    #[test]
    fn test_blackbox_warmup_baseline_smoothing() {
        let mut raw = vec![26.0; 20];
        raw.extend(vec![36.0; 40]);
        let (mean, std, _vals) = bb_compute_baseline(&raw, 12, 0.2, 2.5, true);
        assert!((mean - 26.0).abs() < 1e-9);
        assert!(std > 4.0, "expected smoothed warmup std > 4.0, got {}", std);
        let z = (36.0 - mean) / std;
        assert!(z < 2.8, "expected cold-start step Z < 2.8, got {}", z);

        let full_raw = vec![42.0; 1800];
        let (_fm, fstd, _fv) = bb_compute_baseline(&full_raw, 360, 0.2, 2.5, true);
        assert!((fstd - 0.2).abs() < 1e-9);
    }
}
