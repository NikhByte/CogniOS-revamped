use std::borrow::Cow;
use std::collections::HashSet;

use once_cell::sync::Lazy;
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyList};
use regex::{escape, RegexSet};
use serde_json::Value;

const PROCESS_VOCAB_JSON: &str = include_str!("../../../focusos/rules/process_vocab.json");

const BUCKET_NAMES: [&str; 6] = [
    "COMPILATION",
    "CODING",
    "BROWSING",
    "VIDEO_CALL",
    "GAMING",
    "MEDIA_PROCESSING",
];

struct VocabConfig {
    bucket_regex: RegexSet,
    protected_regex: RegexSet,
    protected_prefixes: Vec<String>,
    non_bucket_binaries: Vec<String>,
    feature_regex: RegexSet,
    infra_exclude: Vec<String>,
}

fn json_string_list(root: &Value, pointer_keys: &[&str]) -> Vec<String> {
    let mut cur = root;
    for k in pointer_keys {
        cur = match cur.get(*k) {
            Some(v) => v,
            None => return Vec::new(),
        };
    }
    cur.as_array()
        .map(|arr| {
            arr.iter()
                .filter_map(|v| v.as_str().map(|s| s.to_ascii_lowercase()))
                .collect()
        })
        .unwrap_or_default()
}

fn build_delimited_pattern(tokens: &[String]) -> String {
    let joined: Vec<String> = tokens.iter().map(|t| escape(t)).collect();
    format!(r"(?:^|[^a-z0-9])(?:{})(?:[^a-z0-9]|$)", joined.join("|"))
}

static VOCAB: Lazy<VocabConfig> = Lazy::new(|| {
    let root: Value =
        serde_json::from_str(PROCESS_VOCAB_JSON).expect("valid process_vocab.json asset");

    let bucket_patterns: Vec<String> = BUCKET_NAMES
        .iter()
        .map(|b| build_delimited_pattern(&json_string_list(&root, &["buckets", b])))
        .collect();
    let bucket_regex = RegexSet::new(bucket_patterns).expect("valid bucket RegexSet");

    let protected_tokens = json_string_list(&root, &["protected"]);
    let protected_regex = RegexSet::new(vec![build_delimited_pattern(&protected_tokens)])
        .expect("valid protected RegexSet");

    let protected_prefixes = json_string_list(&root, &["protected_prefixes"]);
    let non_bucket_binaries = json_string_list(&root, &["non_bucket_binaries"]);

    let feature_patterns = vec![
        build_delimited_pattern(&json_string_list(&root, &["feature_tokens", "vscode"])),
        build_delimited_pattern(&json_string_list(&root, &["feature_tokens", "browser"])),
        build_delimited_pattern(&json_string_list(&root, &["feature_tokens", "compiler"])),
    ];
    let feature_regex = RegexSet::new(feature_patterns).expect("valid feature RegexSet");
    let infra_exclude = json_string_list(&root, &["feature_tokens", "infra_exclude"]);

    VocabConfig {
        bucket_regex,
        protected_regex,
        protected_prefixes,
        non_bucket_binaries,
        feature_regex,
        infra_exclude,
    }
});

#[inline]
fn finite_or_zero(val: f64) -> f64 {
    if val.is_finite() {
        val
    } else {
        0.0
    }
}

#[inline]
fn normalize_proc_name_slice(proc_name: &str) -> String {
    let trimmed = proc_name.trim().to_ascii_lowercase();
    match trimmed.rsplit_once('/') {
        Some((_, base)) => base.to_string(),
        None => trimmed,
    }
}

#[inline]
fn is_non_bucket_binary(name_lower: &str) -> bool {
    let cfg = &*VOCAB;
    if cfg
        .non_bucket_binaries
        .iter()
        .any(|prefix| name_lower.starts_with(prefix.as_str()))
    {
        return true;
    }
    name_lower.starts_with("ld-") && name_lower.contains(".so")
}

#[inline]
fn round_places(val: f64, decimals: i32) -> f64 {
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

#[inline]
fn match_bucket_internal(proc_name: &str) -> Option<&'static str> {
    if proc_name.is_empty() {
        return None;
    }
    let name_lower = normalize_proc_name_slice(proc_name);
    if name_lower.is_empty() || is_non_bucket_binary(&name_lower) {
        return None;
    }
    let matches = VOCAB.bucket_regex.matches(&name_lower);
    matches.into_iter().next().map(|idx| BUCKET_NAMES[idx])
}

#[inline]
fn is_protected_internal(proc_name: &str) -> bool {
    if proc_name.is_empty() {
        return true;
    }
    let raw_lower = proc_name.trim().to_ascii_lowercase();
    if raw_lower.is_empty() {
        return true;
    }
    let prefixes = &VOCAB.protected_prefixes;
    if prefixes.iter().any(|p| raw_lower.starts_with(p.as_str())) {
        return true;
    }
    let name_lower = match raw_lower.rsplit_once('/') {
        Some((_, base)) => base,
        None => raw_lower.as_str(),
    };
    if name_lower.is_empty() || prefixes.iter().any(|p| name_lower.starts_with(p.as_str())) {
        return true;
    }
    VOCAB.protected_regex.is_match(name_lower)
}

#[pyfunction]
pub fn match_process_to_bucket_rs(proc_name: Option<&str>) -> Option<&'static str> {
    proc_name.and_then(match_bucket_internal)
}

#[pyfunction]
pub fn match_processes_batch_rs(
    py: Python<'_>,
    proc_names: Vec<String>,
) -> Vec<Option<&'static str>> {
    py.allow_threads(|| {
        proc_names
            .iter()
            .map(|s| match_bucket_internal(s))
            .collect()
    })
}

#[pyfunction]
pub fn is_protected_process_rs(proc_name: Option<&str>) -> bool {
    match proc_name {
        Some(s) => is_protected_internal(s),
        None => true,
    }
}

#[inline]
fn compute_cpu_attribution_core(
    bucket_cpu_sum: f64,
    system_cpu_used: f64,
    total_cores: i64,
    denominator: &str,
) -> f64 {
    let b_cpu = finite_or_zero(bucket_cpu_sum);
    let s_cpu = finite_or_zero(system_cpu_used);
    if s_cpu <= 0.1 || b_cpu <= 0.0 {
        return 0.0;
    }
    let cores = total_cores.max(1) as f64;
    let bucket_norm_cpu = b_cpu / cores;
    let attr = if denominator == "host_capacity" {
        bucket_norm_cpu / 100.0
    } else {
        bucket_norm_cpu / s_cpu.max(0.1)
    };
    round_places(attr, 4).clamp(0.0, 1.0)
}

#[inline]
fn compute_ram_attribution_core(bucket_rss_mb: f64, system_rss_used_mb: f64) -> f64 {
    let b_ram = finite_or_zero(bucket_rss_mb);
    let s_ram = finite_or_zero(system_rss_used_mb);
    if s_ram <= 1.0 || b_ram <= 0.0 {
        return 0.0;
    }
    let attr = b_ram / s_ram;
    round_places(attr, 4).clamp(0.0, 1.0)
}

#[inline]
fn compute_evidence_score_core(matched_proc_count: i64, bucket: &str) -> f64 {
    if matched_proc_count <= 0 {
        return 0.0;
    }
    let weight = match bucket {
        "COMPILATION" => 1.0,
        "GAMING" => 0.9,
        "MEDIA_PROCESSING" => 0.85,
        "VIDEO_CALL" => 0.80,
        "CODING" | "BROWSING" => 0.7,
        _ => 0.6,
    };
    round_places((matched_proc_count as f64) * weight, 2)
}

#[inline]
fn compute_workload_score_core(
    cpu_attr: f64,
    ram_attr: f64,
    evidence_score: f64,
    persistence_ratio: f64,
    w_cpu: f64,
    w_ram: f64,
    w_evidence: f64,
    w_persistence: f64,
) -> f64 {
    let c_attr = finite_or_zero(cpu_attr);
    let r_attr = finite_or_zero(ram_attr);
    let ev = finite_or_zero(evidence_score);
    let p_ratio = finite_or_zero(persistence_ratio).clamp(0.0, 1.0);
    if c_attr <= 0.0 && r_attr <= 0.0 && ev <= 0.0 {
        return 0.0;
    }
    let norm_evidence = (ev / 3.0).clamp(0.0, 1.0);
    let score = finite_or_zero(w_cpu) * c_attr
        + finite_or_zero(w_ram) * r_attr
        + finite_or_zero(w_evidence) * norm_evidence
        + finite_or_zero(w_persistence) * p_ratio;
    round_places(score, 4)
}

#[pyfunction]
#[pyo3(signature = (bucket_cpu_sum, system_cpu_used, total_cores=1, denominator="active_load"))]
pub fn compute_cpu_attribution_rs(
    bucket_cpu_sum: f64,
    system_cpu_used: f64,
    total_cores: i64,
    denominator: &str,
) -> f64 {
    compute_cpu_attribution_core(bucket_cpu_sum, system_cpu_used, total_cores, denominator)
}

#[pyfunction]
#[pyo3(signature = (bucket_rss_mb, system_rss_used_mb, _denominator="used_memory"))]
pub fn compute_ram_attribution_rs(
    bucket_rss_mb: f64,
    system_rss_used_mb: f64,
    _denominator: &str,
) -> f64 {
    compute_ram_attribution_core(bucket_rss_mb, system_rss_used_mb)
}

#[pyfunction]
pub fn compute_evidence_score_rs(matched_proc_count: i64, bucket: &str) -> f64 {
    compute_evidence_score_core(matched_proc_count, bucket)
}

#[pyfunction]
#[pyo3(signature = (cpu_attr, ram_attr, evidence_score, persistence_ratio=1.0, w_cpu=0.55, w_ram=0.20, w_evidence=0.15, w_persistence=0.10))]
#[allow(clippy::too_many_arguments)]
pub fn compute_workload_score_rs(
    cpu_attr: f64,
    ram_attr: f64,
    evidence_score: f64,
    persistence_ratio: f64,
    w_cpu: f64,
    w_ram: f64,
    w_evidence: f64,
    w_persistence: f64,
) -> f64 {
    compute_workload_score_core(
        cpu_attr,
        ram_attr,
        evidence_score,
        persistence_ratio,
        w_cpu,
        w_ram,
        w_evidence,
        w_persistence,
    )
}

#[inline]
fn finite_mean(vals: &[f64], default: f64) -> f64 {
    let mut sum = 0.0;
    let mut count = 0usize;
    for &v in vals {
        if v.is_finite() {
            sum += v;
            count += 1;
        }
    }
    if count == 0 {
        default
    } else {
        sum / (count as f64)
    }
}

#[inline]
fn finite_max(vals: &[f64], default: f64) -> f64 {
    let mut max_val = f64::NEG_INFINITY;
    let mut found = false;
    for &v in vals {
        if v.is_finite() && (!found || v > max_val) {
            max_val = v;
            found = true;
        }
    }
    if found {
        max_val
    } else {
        default
    }
}

#[inline]
fn finite_pop_var(vals: &[f64], default_single: f64) -> f64 {
    let mut sum = 0.0;
    let mut count = 0usize;
    for &v in vals {
        if v.is_finite() {
            sum += v;
            count += 1;
        }
    }
    if count <= 1 {
        return default_single;
    }
    let mean = sum / (count as f64);
    let mut sq_sum = 0.0;
    for &v in vals {
        if v.is_finite() {
            let d = v - mean;
            sq_sum += d * d;
        }
    }
    sq_sum / (count as f64)
}

#[inline]
fn first_last_finite(vals: &[f64]) -> Option<(f64, f64, usize)> {
    let mut first = 0.0;
    let mut last = 0.0;
    let mut count = 0usize;
    for &v in vals {
        if v.is_finite() {
            if count == 0 {
                first = v;
            }
            last = v;
            count += 1;
        }
    }
    if count == 0 {
        None
    } else {
        Some((first, last, count))
    }
}

fn normalize_nonfinite_json_tokens(s: &str) -> Cow<'_, str> {
    if !s.contains("NaN") && !s.contains("Infinity") {
        return Cow::Borrowed(s);
    }
    let bytes = s.as_bytes();
    let mut out = String::with_capacity(s.len());
    let mut i = 0usize;
    let mut in_str = false;
    let mut escaped = false;
    while i < bytes.len() {
        let b = bytes[i];
        if in_str {
            out.push(b as char);
            if escaped {
                escaped = false;
            } else if b == b'\\' {
                escaped = true;
            } else if b == b'"' {
                in_str = false;
            }
            i += 1;
            continue;
        }
        if b == b'"' {
            in_str = true;
            out.push('"');
            i += 1;
            continue;
        }
        let prev_delim = i == 0
            || matches!(bytes[i - 1], b'[' | b',' | b':' | b' ' | b'\t' | b'\r' | b'\n');
        if prev_delim {
            let rem = &s[i..];
            if rem.starts_with("NaN") {
                let after = bytes.get(i + 3).copied();
                if after.map_or(true, |c| matches!(c, b']' | b',' | b'}' | b' ' | b'\t' | b'\r' | b'\n')) {
                    out.push_str("null");
                    i += 3;
                    continue;
                }
            } else if rem.starts_with("-Infinity") {
                let after = bytes.get(i + 9).copied();
                if after.map_or(true, |c| matches!(c, b']' | b',' | b'}' | b' ' | b'\t' | b'\r' | b'\n')) {
                    out.push_str("null");
                    i += 9;
                    continue;
                }
            } else if rem.starts_with("Infinity") {
                let after = bytes.get(i + 8).copied();
                if after.map_or(true, |c| matches!(c, b']' | b',' | b'}' | b' ' | b'\t' | b'\r' | b'\n')) {
                    out.push_str("null");
                    i += 8;
                    continue;
                }
            }
        }
        out.push(b as char);
        i += 1;
    }
    Cow::Owned(out)
}

#[inline]
fn extract_json_f64(v: &Value) -> Option<f64> {
    if let Some(n) = v.as_f64() {
        Some(if n.is_finite() { n } else { 0.0 })
    } else if let Some(s) = v.as_str() {
        s.trim()
            .parse::<f64>()
            .ok()
            .map(|n| if n.is_finite() { n } else { 0.0 })
    } else {
        None
    }
}

fn scan_process_flags(process_data: &[String]) -> (f64, f64, f64) {
    let mut vscode_active = false;
    let mut browser_active = false;
    let mut compiler_active = false;
    let mut seen: HashSet<&str> = HashSet::new();
    let cfg = &*VOCAB;

    for raw in process_data {
        let trimmed = raw.trim();
        if trimmed.is_empty() || !seen.insert(trimmed) {
            continue;
        }
        if trimmed.starts_with('[') {
            let norm_json = normalize_nonfinite_json_tokens(trimmed);
            if let Ok(Value::Array(items)) = serde_json::from_str::<Value>(&norm_json) {
                for item in items {
                    let (name_str, _cpu_val) = match &item {
                        Value::Array(arr) if !arr.is_empty() => {
                            let n = arr[0].as_str().unwrap_or("");
                            let c = arr.get(1).and_then(extract_json_f64).unwrap_or(0.0);
                            (n, c)
                        }
                        Value::Object(map) => {
                            let n = map.get("name").and_then(|v| v.as_str()).unwrap_or("");
                            let cp = map.get("cpu_percent").and_then(extract_json_f64);
                            let c = match cp {
                                Some(v) if v != 0.0 => v,
                                _ => map.get("cpu").and_then(extract_json_f64).unwrap_or(0.0),
                            };
                            (n, c)
                        }
                        _ => continue,
                    };
                    if name_str.is_empty() {
                        continue;
                    }
                    let name_lower = normalize_proc_name_slice(name_str);
                    if name_lower.is_empty() || is_non_bucket_binary(&name_lower) {
                        continue;
                    }
                    let matches = cfg.feature_regex.matches(&name_lower);
                    if matches.matched(0) {
                        vscode_active = true;
                    }
                    if matches.matched(1) {
                        browser_active = true;
                    }
                    if !compiler_active {
                        let is_infra = cfg
                            .infra_exclude
                            .iter()
                            .any(|sub| name_lower.contains(sub.as_str()));
                        if !is_infra && matches.matched(2) {
                            compiler_active = true;
                        }
                    }
                    if vscode_active && browser_active && compiler_active {
                        return (1.0, 1.0, 1.0);
                    }
                }
                continue;
            }
        }

        let lower = trimmed.to_ascii_lowercase();
        if is_non_bucket_binary(&lower) {
            continue;
        }
        let matches = cfg.feature_regex.matches(&lower);
        if matches.matched(0) {
            vscode_active = true;
        }
        if matches.matched(1) {
            browser_active = true;
        }
        if !compiler_active {
            let is_infra = cfg
                .infra_exclude
                .iter()
                .any(|sub| lower.contains(sub.as_str()));
            if !is_infra && matches.matched(2) {
                compiler_active = true;
            }
        }
        if vscode_active && browser_active && compiler_active {
            return (1.0, 1.0, 1.0);
        }
    }

    (
        if vscode_active { 1.0 } else { 0.0 },
        if browser_active { 1.0 } else { 0.0 },
        if compiler_active { 1.0 } else { 0.0 },
    )
}

#[allow(clippy::too_many_arguments)]
fn extract_features_slices(
    dt: f64,
    cpu_cores: usize,
    cpu_usage: &[f64],
    memory_percent: &[f64],
    swap_percent: &[f64],
    net_bytes_sent: &[f64],
    net_bytes_recv: &[f64],
    net_rate_mb_s: &[f64],
    udp_tcp_ratio: &[f64],
    disk_read_mb_s: &[f64],
    disk_write_mb_s: &[f64],
    total_processes: &[f64],
    num_threads: &[f64],
    load_avg_1: &[f64],
    cpu_ctx_switches: &[f64],
    cpu_user_time: &[f64],
    cpu_system_time: &[f64],
    psi_cpu_some: &[f64],
    psi_mem_some: &[f64],
    psi_io_some: &[f64],
    process_data: &[String],
) -> Vec<f64> {
    let cores = cpu_cores.max(1) as f64;
    let safe_dt = if dt.is_finite() { dt.max(1.0) } else { 1.0 };

    let cpu_mean = finite_mean(cpu_usage, 0.0);
    let cpu_max = finite_max(cpu_usage, 0.0);
    let cpu_variance = finite_pop_var(cpu_usage, 0.0);

    let ram_mean = finite_mean(memory_percent, 0.0);
    let ram_growth_rate = match first_last_finite(memory_percent) {
        Some((first, last, count)) if count >= 1 => last - first,
        _ => 0.0,
    };

    let swap_mean = finite_mean(swap_percent, 0.0);

    let (net_mean, net_symmetry) = match (
        first_last_finite(net_bytes_sent),
        first_last_finite(net_bytes_recv),
    ) {
        (Some((s0, s1, sc)), Some((r0, r1, rc))) if sc >= 2 && rc >= 2 => {
            let sent_delta = (s1 - s0).max(0.0);
            let recv_delta = (r1 - r0).max(0.0);
            let sent_rate_mb = sent_delta / (1048576.0 * safe_dt);
            let recv_rate_mb = recv_delta / (1048576.0 * safe_dt);
            let nm = sent_rate_mb + recv_rate_mb;
            let sym = if nm > 0.02 && sent_rate_mb > 0.005 && recv_rate_mb > 0.005 {
                sent_rate_mb.min(recv_rate_mb) / (sent_rate_mb.max(recv_rate_mb) + 1e-5)
            } else {
                0.03
            };
            (nm, sym)
        }
        _ => (finite_mean(net_rate_mb_s, 0.0), 0.03),
    };
    let net_variance = finite_pop_var(net_rate_mb_s, 0.0);

    let udp_tcp = finite_mean(udp_tcp_ratio, 0.10);

    let disk_len = disk_read_mb_s.len().min(disk_write_mb_s.len());
    let mut disk_sum = 0.0;
    let mut disk_count = 0usize;
    for i in 0..disk_len {
        let r = disk_read_mb_s[i];
        let w = disk_write_mb_s[i];
        if r.is_finite() && w.is_finite() {
            disk_sum += r + w;
            disk_count += 1;
        }
    }
    let disk_io_mean = if disk_count > 0 {
        disk_sum / (disk_count as f64)
    } else {
        0.0
    };

    let process_count_mean = finite_mean(total_processes, 400.0);
    let thread_count_mean = finite_mean(num_threads, process_count_mean * 2.5);

    let load_avg = {
        let mut s = 0.0;
        let mut c = 0usize;
        for &v in load_avg_1 {
            if v.is_finite() {
                s += v;
                c += 1;
            }
        }
        if c > 0 {
            (s / (c as f64)) / cores
        } else {
            cpu_mean / 100.0
        }
    };

    let ctx_switches = match first_last_finite(cpu_ctx_switches) {
        Some((c0, c1, cnt)) if cnt >= 2 => (c1 - c0).max(0.0) / (safe_dt * cores),
        _ => 65.0,
    };

    let cpu_user_system_ratio = match (
        first_last_finite(cpu_user_time),
        first_last_finite(cpu_system_time),
    ) {
        (Some((u0, u1, uc)), Some((s0, s1, sc))) if uc >= 2 && sc >= 2 => {
            let u_delta = (u1 - u0).max(0.0);
            let s_delta = (s1 - s0).max(0.0);
            if u_delta > 0.0 || s_delta > 0.0 {
                u_delta / (s_delta + 1e-5)
            } else {
                10.0
            }
        }
        _ => 10.0,
    };

    let psi_cpu = finite_mean(psi_cpu_some, 0.0);
    let psi_mem = finite_mean(psi_mem_some, 0.0);
    let psi_io = finite_mean(psi_io_some, 0.0);

    let (vscode_active, browser_active, compiler_active) = scan_process_flags(process_data);

    vec![
        cpu_mean,
        cpu_max,
        cpu_variance,
        ram_mean,
        ram_growth_rate,
        swap_mean,
        net_mean,
        net_symmetry,
        net_variance,
        udp_tcp,
        disk_io_mean,
        process_count_mean,
        thread_count_mean,
        load_avg,
        ctx_switches,
        cpu_user_system_ratio,
        psi_cpu,
        psi_mem,
        psi_io,
        vscode_active,
        browser_active,
        compiler_active,
    ]
}

#[pyfunction]
#[allow(clippy::too_many_arguments)]
pub fn extract_features_rs(
    py: Python<'_>,
    dt: f64,
    cpu_cores: usize,
    cpu_usage: Vec<f64>,
    memory_percent: Vec<f64>,
    swap_percent: Vec<f64>,
    net_bytes_sent: Vec<f64>,
    net_bytes_recv: Vec<f64>,
    net_rate_mb_s: Vec<f64>,
    udp_tcp_ratio: Vec<f64>,
    disk_read_mb_s: Vec<f64>,
    disk_write_mb_s: Vec<f64>,
    total_processes: Vec<f64>,
    num_threads: Vec<f64>,
    load_avg_1: Vec<f64>,
    cpu_ctx_switches: Vec<f64>,
    cpu_user_time: Vec<f64>,
    cpu_system_time: Vec<f64>,
    psi_cpu_some: Vec<f64>,
    psi_mem_some: Vec<f64>,
    psi_io_some: Vec<f64>,
    process_data: Vec<String>,
) -> Vec<f64> {
    py.allow_threads(|| {
        extract_features_slices(
            dt,
            cpu_cores,
            &cpu_usage,
            &memory_percent,
            &swap_percent,
            &net_bytes_sent,
            &net_bytes_recv,
            &net_rate_mb_s,
            &udp_tcp_ratio,
            &disk_read_mb_s,
            &disk_write_mb_s,
            &total_processes,
            &num_threads,
            &load_avg_1,
            &cpu_ctx_switches,
            &cpu_user_time,
            &cpu_system_time,
            &psi_cpu_some,
            &psi_mem_some,
            &psi_io_some,
            &process_data,
        )
    })
}

#[pyfunction]
#[allow(clippy::too_many_arguments)]
pub fn extract_features_packed_rs(
    py: Python<'_>,
    dt: f64,
    cpu_cores: usize,
    n_rows: usize,
    packed_f64: &[u8],
    process_data: Vec<String>,
) -> PyResult<Vec<f64>> {
    let expected_bytes = n_rows
        .checked_mul(18)
        .and_then(|v| v.checked_mul(8))
        .ok_or_else(|| PyValueError::new_err("packed buffer dimension overflow"))?;
    if packed_f64.len() != expected_bytes {
        return Err(PyValueError::new_err(format!(
            "Expected {} bytes for 18 x {} f64 columns, got {}",
            expected_bytes,
            n_rows,
            packed_f64.len()
        )));
    }
    let floats: Vec<f64> = packed_f64
        .chunks_exact(8)
        .map(|chunk| f64::from_le_bytes(chunk.try_into().unwrap()))
        .collect();

    Ok(py.allow_threads(|| {
        let col = |idx: usize| -> &[f64] {
            let start = idx * n_rows;
            &floats[start..start + n_rows]
        };
        extract_features_slices(
            dt,
            cpu_cores,
            col(0),
            col(1),
            col(2),
            col(3),
            col(4),
            col(5),
            col(6),
            col(7),
            col(8),
            col(9),
            col(10),
            col(11),
            col(12),
            col(13),
            col(14),
            col(15),
            col(16),
            col(17),
            &process_data,
        )
    }))
}

#[pyfunction]
pub fn classify_process_snapshot_rs<'py>(
    py: Python<'py>,
    names: Vec<String>,
    cpus: Vec<f64>,
    rams: Vec<f64>,
    cpu_threshold: f64,
    ram_threshold: f64,
) -> PyResult<Bound<'py, PyList>> {
    let cpu_t = finite_or_zero(cpu_threshold).max(0.0);
    let ram_t = finite_or_zero(ram_threshold).max(0.0);
    let rows: Vec<(bool, Option<&'static str>, bool)> = py.allow_threads(|| {
        let n = names.len().min(cpus.len()).min(rams.len());
        let mut res = Vec::with_capacity(n);
        for i in 0..n {
            let name = &names[i];
            if is_protected_internal(name) {
                res.push((true, None, false));
                continue;
            }
            let c = finite_or_zero(cpus[i]).max(0.0);
            let r = finite_or_zero(rams[i]).max(0.0);
            let bucket = match_bucket_internal(name);
            let relevant = c >= cpu_t || r >= ram_t;
            res.push((false, bucket, relevant));
        }
        res
    });
    PyList::new(py, rows)
}

#[pyfunction]
#[pyo3(signature = (
    bucket,
    cpu_sum,
    ram_sum,
    proc_count,
    system_cpu,
    system_ram_mb,
    total_cores,
    persistence_ratio,
    w_cpu,
    w_ram,
    w_evidence,
    w_persistence,
    attribution_threshold,
    min_evidence_score,
    active_proc_count=None
))]
#[allow(clippy::too_many_arguments)]
pub fn evaluate_bucket_metrics_rs<'py>(
    py: Python<'py>,
    bucket: &str,
    cpu_sum: f64,
    ram_sum: f64,
    proc_count: i64,
    system_cpu: f64,
    system_ram_mb: f64,
    total_cores: i64,
    persistence_ratio: f64,
    w_cpu: f64,
    w_ram: f64,
    w_evidence: f64,
    w_persistence: f64,
    attribution_threshold: f64,
    min_evidence_score: f64,
    active_proc_count: Option<i64>,
) -> PyResult<Bound<'py, PyDict>> {
    let ev_count = active_proc_count.unwrap_or(proc_count);
    let (cpu_attr, ram_attr, evidence, clamped_pers, score, qualified) = py.allow_threads(|| {
        let ca = compute_cpu_attribution_core(cpu_sum, system_cpu, total_cores, "active_load");
        let ra = compute_ram_attribution_core(ram_sum, system_ram_mb);
        let ev = compute_evidence_score_core(ev_count, bucket);
        let cp = round_places(finite_or_zero(persistence_ratio).clamp(0.0, 1.0), 4);
        let sc = compute_workload_score_core(
            ca,
            ra,
            ev,
            persistence_ratio,
            w_cpu,
            w_ram,
            w_evidence,
            w_persistence,
        );
        let attr_t = finite_or_zero(attribution_threshold);
        let ev_t = finite_or_zero(min_evidence_score);
        let qual = ca >= attr_t || ev >= ev_t;
        (ca, ra, ev, cp, sc, qual)
    });

    let dict = PyDict::new(py);
    dict.set_item("cpu_attribution", cpu_attr)?;
    dict.set_item("ram_attribution", ram_attr)?;
    dict.set_item("evidence_score", evidence)?;
    dict.set_item("persistence_ratio", clamped_pers)?;
    dict.set_item("score", score)?;
    dict.set_item("qualified", qualified)?;
    dict.set_item("process_count", proc_count)?;
    Ok(dict)
}

#[pyfunction]
fn compute_persistence_ratio_rs(active_cycles: i64, window_size: i64) -> f64 {
    if window_size <= 0 || active_cycles <= 0 {
        return 0.0;
    }
    let ratio = (active_cycles as f64) / (window_size as f64);
    round_places(ratio.clamp(0.0, 1.0), 4)
}

#[pymodule]
fn focusos_kernel(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(match_process_to_bucket_rs, m)?)?;
    m.add_function(wrap_pyfunction!(match_processes_batch_rs, m)?)?;
    m.add_function(wrap_pyfunction!(is_protected_process_rs, m)?)?;
    m.add_function(wrap_pyfunction!(compute_cpu_attribution_rs, m)?)?;
    m.add_function(wrap_pyfunction!(compute_ram_attribution_rs, m)?)?;
    m.add_function(wrap_pyfunction!(compute_evidence_score_rs, m)?)?;
    m.add_function(wrap_pyfunction!(compute_persistence_ratio_rs, m)?)?;
    m.add_function(wrap_pyfunction!(compute_workload_score_rs, m)?)?;
    m.add_function(wrap_pyfunction!(extract_features_rs, m)?)?;
    m.add_function(wrap_pyfunction!(extract_features_packed_rs, m)?)?;
    m.add_function(wrap_pyfunction!(classify_process_snapshot_rs, m)?)?;
    m.add_function(wrap_pyfunction!(evaluate_bucket_metrics_rs, m)?)?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_vocab_and_non_bucket_exclusions() {
        assert_eq!(match_bucket_internal("/usr/bin/clang++-18"), Some("COMPILATION"));
        assert_eq!(match_bucket_internal("ld"), Some("COMPILATION"));
        assert_eq!(match_bucket_internal("ld-linux-x86-64.so.2"), None);
        assert_eq!(match_bucket_internal("google-chrome"), Some("BROWSING"));
        assert_eq!(match_bucket_internal("bash"), Some("CODING"));
        assert!(is_protected_internal("kworker/u16:2-events_unbound"));
        assert!(is_protected_internal("cognios-daemon"));
        assert!(!is_protected_internal("uninitialized"));
    }

    #[test]
    fn test_non_finite_clamping_and_evidence_weights() {
        assert_eq!(compute_cpu_attribution_core(f64::NAN, 80.0, 4, "active_load"), 0.0);
        assert_eq!(compute_ram_attribution_core(500.0, f64::INFINITY), 0.0);
        assert_eq!(
            compute_workload_score_core(f64::NAN, 0.2, 1.0, 0.5, 0.55, 0.2, 0.15, 0.1),
            0.14
        );
        assert_eq!(compute_evidence_score_core(2, "MEDIA_PROCESSING"), 1.7);
        assert_eq!(compute_evidence_score_core(2, "VIDEO_CALL"), 1.6);
    }

    #[test]
    fn test_json_flags_nan_string_and_cpu_fallback() {
        let pdata = vec![
            r#"[["qrcode-scanner", 88.0, 2.0]]"#.to_string(),
            r#"[{"name": "firefox", "cpu_percent": NaN, "cpu": "12.5"}]"#.to_string(),
            r#"[{"name": "clang-17", "cpu_percent": 0.0, "cpu": 65.0}]"#.to_string(),
        ];
        let (vscode, browser, compiler) = scan_process_flags(&pdata);
        assert_eq!(vscode, 0.0);
        assert_eq!(browser, 1.0);
        assert_eq!(compiler, 1.0);
    }
}
