use once_cell::sync::Lazy;
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyList};
use regex::{escape, RegexSet};
use serde_json::Value;

const BUCKET_NAMES: [&str; 6] = [
    "COMPILATION",
    "CODING",
    "BROWSING",
    "VIDEO_CALL",
    "GAMING",
    "MEDIA_PROCESSING",
];

const COMPILATION_TOKENS: &[&str] = &[
    "gcc", "g++", "cc1", "cc1plus", "clang", "clang++", "make", "cmake", "ninja", "rustc",
    "cargo", "javac", "ld", "as", "collect2", "mvn", "gradle", "go",
];

const CODING_TOKENS: &[&str] = &[
    "code",
    "code-insiders",
    "cursor",
    "pycharm",
    "idea",
    "sublime_text",
    "sublime",
    "vim",
    "nvim",
    "emacs",
    "gedit",
    "kate",
    "antigravity-ide",
    "antigravity",
    "python",
    "python3",
    "node",
    "npm",
    "yarn",
    "git",
    "bash",
    "zsh",
    "fish",
    "rust-analyzer",
    "gopls",
    "pytest",
    "agy",
    "terminal",
    "gnome-terminal",
    "gnome-terminal-server",
    "alacritty",
    "kitty",
    "wezterm",
    "tmux",
];

const BROWSING_TOKENS: &[&str] = &[
    "chrome",
    "chromium",
    "google-chrome",
    "google-chrome-stable",
    "firefox",
    "brave",
    "msedge",
    "opera",
    "vivaldi",
    "epiphany",
];

const VIDEO_CALL_TOKENS: &[&str] = &[
    "zoom", "teams", "discord", "meet", "slack", "skype", "webex", "telegram",
];

const GAMING_TOKENS: &[&str] = &[
    "steam", "csgo", "dota2", "hl2_linux", "minecraft", "lutris", "wine", "proton",
];

const MEDIA_PROCESSING_TOKENS: &[&str] = &[
    "ffmpeg", "handbrake", "blender", "kdenlive", "obs", "vlc",
];

const PROTECTED_TOKENS: &[&str] = &[
    "systemd",
    "init",
    "kthreadd",
    "migration",
    "ksoftirqd",
    "kworker",
    "rcu_sched",
    "rcu_preempt",
    "rcu",
    "watchdog",
    "kdevtmpfs",
    "xorg",
    "pipewire",
    "pulseaudio",
    "gnome-shell",
    "plasmashell",
    "sddm",
    "lightdm",
    "gdm",
    "wayland",
    "dbus-daemon",
    "networkmanager",
    "wireplumber",
    "mutter",
    "systemd-resolved",
    "systemd-udevd",
    "systemd-journald",
    "polkitd",
    "accounts-daemon",
    "irqbalance",
    "mutter-x11-frames",
    "upowerd",
];

const FEATURE_VSCODE_TOKENS: &[&str] = &[
    "code",
    "code-insiders",
    "vsls-agent",
    "antigravity",
    "antigravity-ide",
    "sublime",
    "sublime_text",
    "pycharm",
    "cursor",
    "idea",
    "nvim",
    "vim",
];

const FEATURE_BROWSER_TOKENS: &[&str] = &[
    "chrome",
    "chromium",
    "google-chrome",
    "google-chrome-stable",
    "firefox",
    "brave",
    "msedge",
    "opera",
    "vivaldi",
];

const FEATURE_COMPILER_TOKENS: &[&str] = &[
    "gcc", "cc1", "cc1plus", "g++", "clang", "clang++", "rustc", "javac", "make", "ninja",
    "cargo", "ld", "as", "collect2", "cmake",
];

const INFRA_EXCLUDE_SUBSTRINGS: &[&str] = &[
    "python",
    "python3",
    "cognios",
    "streamlit",
    "cognios_as_daemon",
];

fn build_delimited_pattern(tokens: &[&str]) -> String {
    let joined: Vec<String> = tokens.iter().map(|t| escape(t)).collect();
    format!(r"(?:^|[^a-z0-9])(?:{})(?:[^a-z0-9]|$)", joined.join("|"))
}

static BUCKET_REGEX_SET: Lazy<RegexSet> = Lazy::new(|| {
    let patterns = vec![
        build_delimited_pattern(COMPILATION_TOKENS),
        build_delimited_pattern(CODING_TOKENS),
        build_delimited_pattern(BROWSING_TOKENS),
        build_delimited_pattern(VIDEO_CALL_TOKENS),
        build_delimited_pattern(GAMING_TOKENS),
        build_delimited_pattern(MEDIA_PROCESSING_TOKENS),
    ];
    RegexSet::new(patterns).expect("valid workload bucket RegexSet")
});

static PROTECTED_REGEX_SET: Lazy<RegexSet> = Lazy::new(|| {
    RegexSet::new(vec![build_delimited_pattern(PROTECTED_TOKENS)])
        .expect("valid protected process RegexSet")
});

static FEATURE_FLAG_REGEX_SET: Lazy<RegexSet> = Lazy::new(|| {
    let patterns = vec![
        build_delimited_pattern(FEATURE_VSCODE_TOKENS),
        build_delimited_pattern(FEATURE_BROWSER_TOKENS),
        build_delimited_pattern(FEATURE_COMPILER_TOKENS),
    ];
    RegexSet::new(patterns).expect("valid feature indicator RegexSet")
});

#[inline]
fn normalize_proc_name(proc_name: &str) -> String {
    let trimmed = proc_name.trim().to_ascii_lowercase();
    match trimmed.rsplit_once('/') {
        Some((_, base)) => base.to_string(),
        None => trimmed,
    }
}

#[inline]
fn round_places(val: f64, decimals: i32) -> f64 {
    if !val.is_finite() {
        return val;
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
    let name_lower = normalize_proc_name(proc_name);
    if name_lower.is_empty() {
        return None;
    }
    let matches = BUCKET_REGEX_SET.matches(&name_lower);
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
    if raw_lower.starts_with("kworker")
        || raw_lower.starts_with("rcu")
        || raw_lower.starts_with("mt76")
    {
        return true;
    }
    let name_lower = match raw_lower.rsplit_once('/') {
        Some((_, base)) => base,
        None => raw_lower.as_str(),
    };
    if name_lower.is_empty()
        || name_lower.starts_with("kworker")
        || name_lower.starts_with("rcu")
        || name_lower.starts_with("mt76")
    {
        return true;
    }
    PROTECTED_REGEX_SET.is_match(name_lower)
}

#[pyfunction]
pub fn match_process_to_bucket_rs(proc_name: Option<&str>) -> Option<&'static str> {
    match proc_name {
        Some(s) => match_bucket_internal(s),
        None => None,
    }
}

#[pyfunction]
pub fn match_processes_batch_rs(proc_names: Vec<String>) -> Vec<Option<&'static str>> {
    proc_names
        .iter()
        .map(|s| match_bucket_internal(s))
        .collect()
}

#[pyfunction]
pub fn is_protected_process_rs(proc_name: Option<&str>) -> bool {
    match proc_name {
        Some(s) => is_protected_internal(s),
        None => true,
    }
}

#[pyfunction]
#[pyo3(signature = (bucket_cpu_sum, system_cpu_used, total_cores=1, denominator="active_load"))]
pub fn compute_cpu_attribution_rs(
    bucket_cpu_sum: f64,
    system_cpu_used: f64,
    total_cores: i64,
    denominator: &str,
) -> f64 {
    if system_cpu_used <= 0.1 || bucket_cpu_sum <= 0.0 {
        return 0.0;
    }
    let cores = total_cores.max(1) as f64;
    let bucket_norm_cpu = bucket_cpu_sum / cores;
    let attr = if denominator == "host_capacity" {
        bucket_norm_cpu / 100.0
    } else {
        bucket_norm_cpu / system_cpu_used.max(0.1)
    };
    round_places(attr, 4).clamp(0.0, 1.0)
}

#[pyfunction]
#[pyo3(signature = (bucket_rss_mb, system_rss_used_mb, _denominator="used_memory"))]
pub fn compute_ram_attribution_rs(
    bucket_rss_mb: f64,
    system_rss_used_mb: f64,
    _denominator: &str,
) -> f64 {
    if system_rss_used_mb <= 1.0 || bucket_rss_mb <= 0.0 {
        return 0.0;
    }
    let attr = bucket_rss_mb / system_rss_used_mb;
    round_places(attr, 4).clamp(0.0, 1.0)
}

#[pyfunction]
pub fn compute_evidence_score_rs(matched_proc_count: i64, bucket: &str) -> f64 {
    if matched_proc_count <= 0 {
        return 0.0;
    }
    let weight = match bucket {
        "COMPILATION" => 1.0,
        "GAMING" => 0.9,
        "CODING" | "BROWSING" => 0.7,
        _ => 0.6,
    };
    round_places((matched_proc_count as f64) * weight, 2)
}

#[pyfunction]
#[pyo3(signature = (cpu_attr, ram_attr, evidence_score, persistence_ratio=1.0, w_cpu=0.55, w_ram=0.20, w_evidence=0.15, w_persistence=0.10))]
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
    if cpu_attr <= 0.0 && ram_attr <= 0.0 && evidence_score <= 0.0 {
        return 0.0;
    }
    let norm_evidence = (evidence_score / 3.0).min(1.0);
    let clamped_pers = persistence_ratio.clamp(0.0, 1.0);
    let score = w_cpu * cpu_attr
        + w_ram * ram_attr
        + w_evidence * norm_evidence
        + w_persistence * clamped_pers;
    round_places(score, 4)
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
        if v.is_finite() {
            if !found || v > max_val {
                max_val = v;
                found = true;
            }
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

fn scan_process_flags(process_data: &[String]) -> (f64, f64, f64) {
    let mut vscode_active = false;
    let mut browser_active = false;
    let mut compiler_active = false;

    for raw in process_data {
        let trimmed = raw.trim();
        if trimmed.is_empty() {
            continue;
        }
        if let Ok(Value::Array(items)) = serde_json::from_str::<Value>(trimmed) {
            for item in items {
                let (name_str, cpu_val) = match &item {
                    Value::Array(arr) if !arr.is_empty() => {
                        let n = arr[0].as_str().unwrap_or("");
                        let c = if arr.len() > 1 {
                            arr[1].as_f64().unwrap_or(0.0)
                        } else {
                            0.0
                        };
                        (n, c)
                    }
                    Value::Object(map) => {
                        let n = map.get("name").and_then(|v| v.as_str()).unwrap_or("");
                        let c = map
                            .get("cpu_percent")
                            .or_else(|| map.get("cpu"))
                            .and_then(|v| v.as_f64())
                            .unwrap_or(0.0);
                        (n, c)
                    }
                    _ => continue,
                };
                if name_str.is_empty() {
                    continue;
                }
                let name_lower = normalize_proc_name(name_str);
                if name_lower.is_empty() {
                    continue;
                }
                let matches = FEATURE_FLAG_REGEX_SET.matches(&name_lower);
                if matches.matched(0) {
                    vscode_active = true;
                }
                if matches.matched(1) {
                    browser_active = true;
                }
                if !compiler_active {
                    let is_infra = INFRA_EXCLUDE_SUBSTRINGS
                        .iter()
                        .any(|sub| name_lower.contains(sub));
                    if !is_infra {
                        if matches.matched(2) || (name_lower.contains("code") && cpu_val > 50.0) {
                            compiler_active = true;
                        }
                    }
                }
                if vscode_active && browser_active && compiler_active {
                    return (1.0, 1.0, 1.0);
                }
            }
        } else {
            let lower = trimmed.to_ascii_lowercase();
            let matches = FEATURE_FLAG_REGEX_SET.matches(&lower);
            if matches.matched(0) {
                vscode_active = true;
            }
            if matches.matched(1) {
                browser_active = true;
            }
            if !compiler_active {
                let is_infra = INFRA_EXCLUDE_SUBSTRINGS
                    .iter()
                    .any(|sub| lower.contains(sub));
                if !is_infra && matches.matched(2) {
                    compiler_active = true;
                }
            }
        }
    }

    (
        if vscode_active { 1.0 } else { 0.0 },
        if browser_active { 1.0 } else { 0.0 },
        if compiler_active { 1.0 } else { 0.0 },
    )
}

#[pyfunction]
#[allow(clippy::too_many_arguments)]
pub fn extract_features_rs(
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
    let cores = cpu_cores.max(1) as f64;
    let safe_dt = dt.max(1.0);

    // 1-3. CPU statistics
    let cpu_mean = finite_mean(&cpu_usage, 0.0);
    let cpu_max = finite_max(&cpu_usage, 0.0);
    let cpu_variance = finite_pop_var(&cpu_usage, 0.0);

    // 4-5. RAM statistics
    let ram_mean = finite_mean(&memory_percent, 0.0);
    let ram_growth_rate = match first_last_finite(&memory_percent) {
        Some((first, last, count)) if count >= 1 => last - first,
        _ => 0.0,
    };

    // 6. Swap usage percent
    let swap_mean = finite_mean(&swap_percent, 0.0);

    // 7-9. Network statistics (MB/s and (MB/s)^2)
    let (net_mean, net_symmetry) = match (
        first_last_finite(&net_bytes_sent),
        first_last_finite(&net_bytes_recv),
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
        _ => (finite_mean(&net_rate_mb_s, 0.0), 0.03),
    };
    let net_variance = finite_pop_var(&net_rate_mb_s, 0.0);

    // 10. UDP to TCP socket ratio
    let udp_tcp = finite_mean(&udp_tcp_ratio, 0.10);

    // 11. Disk I/O mean (MB/s)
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

    // 12-13. Process & Thread counts (aligned with layer1_sys.total_processes and layer1_sys.num_threads)
    let process_count_mean = finite_mean(&total_processes, 400.0);
    let thread_count_mean = finite_mean(&num_threads, process_count_mean * 2.5);

    // 14. Load average per core
    let load_avg = {
        let mut s = 0.0;
        let mut c = 0usize;
        for &v in &load_avg_1 {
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

    // 15. Context switches per second per core
    let ctx_switches = match first_last_finite(&cpu_ctx_switches) {
        Some((c0, c1, cnt)) if cnt >= 2 => (c1 - c0).max(0.0) / (safe_dt * cores),
        _ => 65.0,
    };

    // 16. CPU user/system ratio
    let cpu_user_system_ratio = match (
        first_last_finite(&cpu_user_time),
        first_last_finite(&cpu_system_time),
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

    // 17-19. Linux PSI (some avg10 %)
    let psi_cpu = finite_mean(&psi_cpu_some, 0.0);
    let psi_mem = finite_mean(&psi_mem_some, 0.0);
    let psi_io = finite_mean(&psi_io_some, 0.0);

    // 20-22. Process flags
    let (vscode_active, browser_active, compiler_active) = scan_process_flags(&process_data);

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
pub fn classify_process_snapshot_rs<'py>(
    py: Python<'py>,
    names: Vec<String>,
    cpus: Vec<f64>,
    rams: Vec<f64>,
    cpu_threshold: f64,
    ram_threshold: f64,
) -> PyResult<Bound<'py, PyList>> {
    // Returns per-process classification tuples: (is_protected, bucket_or_none, is_relevant)
    let n = names.len().min(cpus.len()).min(rams.len());
    let out = PyList::empty(py);
    for i in 0..n {
        let name = &names[i];
        if is_protected_internal(name) {
            out.append((true, Option::<&str>::None, false))?;
            continue;
        }
        let bucket = match_bucket_internal(name);
        let relevant = cpus[i] >= cpu_threshold || rams[i] >= ram_threshold || bucket.is_some();
        out.append((false, bucket, relevant))?;
    }
    Ok(out)
}

#[pyfunction]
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
) -> PyResult<Bound<'py, PyDict>> {
    let cpu_attr = compute_cpu_attribution_rs(cpu_sum, system_cpu, total_cores, "active_load");
    let ram_attr = compute_ram_attribution_rs(ram_sum, system_ram_mb, "used_memory");
    let evidence = compute_evidence_score_rs(proc_count, bucket);
    let clamped_pers = round_places(persistence_ratio.clamp(0.0, 1.0), 4);
    let score = compute_workload_score_rs(
        cpu_attr,
        ram_attr,
        evidence,
        persistence_ratio,
        w_cpu,
        w_ram,
        w_evidence,
        w_persistence,
    );
    let qualified = cpu_attr >= attribution_threshold || evidence >= min_evidence_score;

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
    m.add_function(wrap_pyfunction!(classify_process_snapshot_rs, m)?)?;
    m.add_function(wrap_pyfunction!(evaluate_bucket_metrics_rs, m)?)?;
    Ok(())
}
