use std::collections::{HashMap, HashSet, VecDeque};
use std::fs::{self, File};
use std::io::Read;
use std::path::{Path, PathBuf};
use std::sync::Mutex;
use std::time::{Instant, SystemTime, UNIX_EPOCH};

use once_cell::sync::Lazy;
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyList, PyTuple};

use crate::round_places;

static SCANNER_MONO_EPOCH: Lazy<Instant> = Lazy::new(Instant::now);

#[inline]
fn monotonic_now_sec() -> f64 {
    SCANNER_MONO_EPOCH.elapsed().as_secs_f64()
}

#[inline]
fn wall_now_sec() -> f64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs_f64())
        .unwrap_or(0.0)
}

#[inline]
pub(crate) fn is_excluded_process_name(name: &str) -> bool {
    let lower = name.to_ascii_lowercase();
    if matches!(
        lower.as_str(),
        "chrome_crashpad_handler" | "nacl_helper" | "chrome_sandbox"
    ) {
        return true;
    }
    lower.contains("cognios") || lower.contains("streamlit")
}

#[inline]
fn format_bytes_human(num_bytes: u64) -> String {
    let mut val = num_bytes as f64;
    for unit in ["B", "KB", "MB", "GB", "TB"] {
        if val.abs() < 1024.0 || unit == "TB" {
            return format!("{:.1} {}", val, unit);
        }
        val /= 1024.0;
    }
    format!("{} B", num_bytes)
}

#[inline]
fn state_char_to_status(ch: char) -> &'static str {
    match ch {
        'R' => "running",
        'S' => "sleeping",
        'D' => "disk-sleep",
        'T' => "stopped",
        't' => "tracing-stop",
        'Z' => "zombie",
        'X' | 'x' => "dead",
        'K' => "wake-kill",
        'W' => "waking",
        'I' => "idle",
        'P' => "parked",
        _ => "unknown",
    }
}

#[derive(Clone, Debug)]
pub(crate) struct ProcStatFields {
    pub(crate) comm: String,
    pub(crate) state_char: char,
    pub(crate) ppid: i64,
    pub(crate) utime: u64,
    pub(crate) stime: u64,
    pub(crate) nice: i64,
    pub(crate) num_threads: u64,
    pub(crate) starttime_ticks: u64,
    pub(crate) rss_pages: u64,
}

#[derive(Clone, Debug, Default)]
struct ProcStatusFields {
    state_char: Option<char>,
    ppid: Option<i64>,
    vm_rss_bytes: Option<u64>,
    threads: Option<u64>,
    invol_ctx_switches: Option<u64>,
}

/// Parses `/proc/<pid>/stat` safely by locating the first `(` and LAST `)` delimiter
/// so process names containing spaces, parentheses, or newlines never corrupt field offsets.
pub(crate) fn parse_pid_stat_str(content: &str) -> Option<ProcStatFields> {
    let open_paren = content.find('(')?;
    let close_paren = content.rfind(')')?;
    if close_paren <= open_paren {
        return None;
    }
    let comm = content[open_paren + 1..close_paren].to_string();
    let rest = &content[close_paren + 1..];

    let mut it = rest.split_whitespace();
    // Field 3 (rest[0]): state
    let state_char = it.next()?.chars().next()?;
    // Field 4 (rest[1]): ppid
    let ppid = it.next()?.parse::<i64>().ok()?;
    // Skip fields 5..13 (rest[2..10]): pgrp, session, tty_nr, tpgid, flags, minflt, cminflt, majflt, cmajflt
    let utime = it.nth(9)?.parse::<u64>().ok()?; // Field 14 (rest[11])
    let stime = it.next()?.parse::<u64>().ok()?; // Field 15 (rest[12])
    // Skip fields 16..18 (rest[13..15]): cutime, cstime, priority
    let nice = it.nth(3)?.parse::<i64>().ok()?; // Field 19 (rest[16])
    let num_threads = it.next()?.parse::<u64>().ok()?; // Field 20 (rest[17])
    // Skip field 21 (rest[18]): itrealvalue
    let starttime_ticks = it.nth(1)?.parse::<u64>().ok()?; // Field 22 (rest[19])
    // Skip field 23 (rest[20]): vsize
    let rss_pages = it
        .nth(1)
        .and_then(|s| s.parse::<i64>().ok())
        .map(|v| v.max(0) as u64)
        .unwrap_or(0);

    Some(ProcStatFields {
        comm,
        state_char,
        ppid,
        utime,
        stime,
        nice,
        num_threads,
        starttime_ticks,
        rss_pages,
    })
}

/// Reads a small `/proc` pseudo-file into a reusable scratch buffer without `fstat` or progressive reallocs.
pub(crate) fn read_proc_into<'a>(path: &Path, buf: &'a mut Vec<u8>) -> Option<&'a [u8]> {
    let mut file = File::open(path).ok()?;
    let mut stack_buf = [0u8; 4096];
    let n = loop {
        match file.read(&mut stack_buf) {
            Ok(n) => break n,
            Err(e) if e.kind() == std::io::ErrorKind::Interrupted => continue,
            Err(_) => return None,
        }
    };
    buf.clear();
    buf.extend_from_slice(&stack_buf[..n]);
    if n == stack_buf.len() {
        let _ = file.read_to_end(buf);
    }
    Some(buf.as_slice())
}

#[inline]
pub(crate) fn parse_u64_ascii(bytes: &[u8]) -> Option<u64> {
    let mut i = 0;
    while i < bytes.len() && bytes[i].is_ascii_whitespace() {
        i += 1;
    }
    if i >= bytes.len() || !bytes[i].is_ascii_digit() {
        return None;
    }
    let mut val: u64 = 0;
    while i < bytes.len() && bytes[i].is_ascii_digit() {
        val = val.checked_mul(10)?.checked_add((bytes[i] - b'0') as u64)?;
        i += 1;
    }
    Some(val)
}

#[inline]
fn parse_i64_ascii(bytes: &[u8]) -> Option<i64> {
    let mut i = 0;
    while i < bytes.len() && bytes[i].is_ascii_whitespace() {
        i += 1;
    }
    if i >= bytes.len() {
        return None;
    }
    let neg = if bytes[i] == b'-' {
        i += 1;
        true
    } else {
        false
    };
    if i >= bytes.len() || !bytes[i].is_ascii_digit() {
        return None;
    }
    let mut val: i64 = 0;
    while i < bytes.len() && bytes[i].is_ascii_digit() {
        val = val.checked_mul(10)?.checked_add((bytes[i] - b'0') as i64)?;
        i += 1;
    }
    Some(if neg { -val } else { val })
}

/// Parses `/proc/<pid>/status` bytes for VmRSS, Threads, PPid, State, and (optionally) nonvoluntary_ctxt_switches.
fn parse_pid_status_bytes(content: &[u8], need_invol: bool) -> ProcStatusFields {
    let mut out = ProcStatusFields::default();
    let mut found_mask: u8 = 0;
    let target_mask: u8 = if need_invol { 0b1_1111 } else { 0b0_1111 };

    for line in content.split(|&b| b == b'\n') {
        if line.is_empty() {
            continue;
        }
        match line[0] {
            b'S' => {
                if let Some(rest) = line.strip_prefix(b"State:") {
                    for &b in rest {
                        if !b.is_ascii_whitespace() {
                            out.state_char = Some(b as char);
                            found_mask |= 0b0_0001;
                            break;
                        }
                    }
                }
            }
            b'P' => {
                if let Some(rest) = line.strip_prefix(b"PPid:") {
                    if let Some(v) = parse_i64_ascii(rest) {
                        out.ppid = Some(v);
                        found_mask |= 0b0_0010;
                    }
                }
            }
            b'V' => {
                if let Some(rest) = line.strip_prefix(b"VmRSS:") {
                    if let Some(kb) = parse_u64_ascii(rest) {
                        out.vm_rss_bytes = Some(kb.saturating_mul(1024));
                        found_mask |= 0b0_0100;
                    }
                }
            }
            b'T' => {
                if let Some(rest) = line.strip_prefix(b"Threads:") {
                    if let Some(v) = parse_u64_ascii(rest) {
                        out.threads = Some(v);
                        found_mask |= 0b0_1000;
                    }
                }
            }
            b'n' if need_invol => {
                if let Some(rest) = line.strip_prefix(b"nonvoluntary_ctxt_switches:") {
                    if let Some(v) = parse_u64_ascii(rest) {
                        out.invol_ctx_switches = Some(v);
                        found_mask |= 0b1_0000;
                    }
                }
            }
            _ => {}
        }
        if found_mask == target_mask {
            break;
        }
    }
    out
}

/// Resolves full process name when `/proc/<pid>/stat` comm is truncated at 15 chars,
/// matching `psutil._pslinux.Process.name()`.
pub(crate) fn resolve_proc_name_buf(
    cmdline_path: &Path,
    comm: &str,
    scratch: &mut Vec<u8>,
) -> String {
    if comm.len() < 15 {
        return comm.to_string();
    }
    let Some(raw) = read_proc_into(cmdline_path, scratch) else {
        return comm.to_string();
    };
    if raw.is_empty() {
        return comm.to_string();
    }
    let first_arg = raw.split(|&b| b == 0).next().unwrap_or(&[]);
    if first_arg.is_empty() {
        return comm.to_string();
    }
    let arg_str = String::from_utf8_lossy(first_arg);
    let base = match arg_str.rsplit_once('/') {
        Some((_, b)) if !b.is_empty() => b,
        _ => arg_str.as_ref(),
    };
    if base.starts_with(comm) {
        base.to_string()
    } else {
        comm.to_string()
    }
}

pub(crate) fn read_boot_time_sec(proc_root: &Path) -> f64 {
    let Ok(content) = fs::read_to_string(proc_root.join("stat")) else {
        return 0.0;
    };
    for line in content.lines() {
        if let Some(rest) = line.strip_prefix("btime") {
            if let Ok(v) = rest.trim().parse::<f64>() {
                if v.is_finite() {
                    return v;
                }
            }
        }
    }
    0.0
}

fn read_total_ram_bytes(proc_root: &Path) -> u64 {
    let Ok(content) = fs::read_to_string(proc_root.join("meminfo")) else {
        return 1;
    };
    for line in content.lines() {
        if let Some(rest) = line.strip_prefix("MemTotal:") {
            if let Some(tok) = rest.split_whitespace().next() {
                if let Ok(kb) = tok.parse::<u64>() {
                    return kb.saturating_mul(1024).max(1);
                }
            }
        }
    }
    1
}

fn count_pid_fds_verified(proc_root: &Path, pid: i64, expected_starttime: u64) -> u64 {
    let pid_dir = proc_root.join(pid.to_string());
    let Ok(stat_raw) = fs::read_to_string(pid_dir.join("stat")) else {
        return 0;
    };
    let Some(parsed) = parse_pid_stat_str(&stat_raw) else {
        return 0;
    };
    if parsed.starttime_ticks != expected_starttime {
        return 0;
    }
    match fs::read_dir(pid_dir.join("fd")) {
        Ok(entries) => entries.count() as u64,
        Err(_) => 0,
    }
}

#[derive(Clone, Debug)]
struct TrackedProc {
    pid: i64,
    starttime_ticks: u64,
    create_time: f64,
    last_cputime: f64,
    last_time: f64,
    last_cpu_percent: f64,
    cpu_window: VecDeque<f64>,
    ram_window: VecDeque<f64>,
    ppid: i64,
    raw_comm: String,
    name: String,
    status: &'static str,
    nice: i64,
    num_threads: u64,
    rss_bytes: u64,
    rss_mb: f64,
    memory_percent: f64,
}

struct ScannerState {
    tracked: HashMap<(i64, u64), TrackedProc>,
    tick_seq: u64,
    delta_tick_count: u64,
    has_primed: bool,
    boot_time_sec: f64,
    total_system_ram: u64,
}

impl ScannerState {
    fn new(boot_time_sec: f64, total_system_ram: u64) -> Self {
        Self {
            tracked: HashMap::new(),
            tick_seq: 0,
            delta_tick_count: 0,
            has_primed: false,
            boot_time_sec,
            total_system_ram: total_system_ram.max(1),
        }
    }

    fn reset(&mut self) {
        self.tracked.clear();
        self.tick_seq = 0;
        self.delta_tick_count = 0;
        self.has_primed = false;
    }
}

struct RawProcSample {
    pid: i64,
    starttime_ticks: u64,
    create_time: f64,
    cur_cputime: f64,
    ppid: i64,
    raw_comm: String,
    name: String,
    status: &'static str,
    nice: i64,
    num_threads: u64,
    rss_bytes: u64,
    invol_ctx: Option<u64>,
}

fn scan_proc_chunk(
    proc_root: &Path,
    pids: &[(i64, String)],
    boot_time_sec: f64,
    safe_tck: f64,
    safe_page: u64,
    need_invol: bool,
    prev_tracked: Option<&HashMap<(i64, u64), TrackedProc>>,
) -> Vec<RawProcSample> {
    let mut out = Vec::with_capacity(pids.len());
    let mut scratch: Vec<u8> = Vec::with_capacity(4096);
    let mut path_buf = proc_root.to_path_buf();

    for (pid, pid_str) in pids {
        path_buf.push(pid_str);

        path_buf.push("stat");
        let stat_opt = read_proc_into(&path_buf, &mut scratch).and_then(|bytes| {
            let s = std::str::from_utf8(bytes).ok()?;
            parse_pid_stat_str(s)
        });
        path_buf.pop();

        let Some(stat) = stat_opt else {
            path_buf.pop();
            continue;
        };

        path_buf.push("status");
        let status_parsed = read_proc_into(&path_buf, &mut scratch)
            .map(|bytes| parse_pid_status_bytes(bytes, need_invol))
            .unwrap_or_default();
        path_buf.pop();

        let state_ch = status_parsed.state_char.unwrap_or(stat.state_char);
        let status = state_char_to_status(state_ch);
        let ppid = status_parsed.ppid.unwrap_or(stat.ppid);
        let num_threads = status_parsed.threads.unwrap_or(stat.num_threads).max(1);
        let rss_bytes = status_parsed
            .vm_rss_bytes
            .unwrap_or_else(|| stat.rss_pages.saturating_mul(safe_page));

        let raw_comm = stat.comm;
        let name = if raw_comm.len() < 15 || ((*pid == 2 || ppid == 2) && stat.rss_pages == 0) {
            raw_comm.clone()
        } else if let Some(cached) = prev_tracked.and_then(|m| m.get(&(*pid, stat.starttime_ticks)))
        {
            if cached.raw_comm == raw_comm {
                cached.name.clone()
            } else {
                path_buf.push("cmdline");
                let resolved = resolve_proc_name_buf(&path_buf, &raw_comm, &mut scratch);
                path_buf.pop();
                resolved
            }
        } else {
            path_buf.push("cmdline");
            let resolved = resolve_proc_name_buf(&path_buf, &raw_comm, &mut scratch);
            path_buf.pop();
            resolved
        };

        path_buf.pop();

        let cur_cputime = ((stat.utime.saturating_add(stat.stime)) as f64) / safe_tck;
        let create_time = boot_time_sec + (stat.starttime_ticks as f64) / safe_tck;

        out.push(RawProcSample {
            pid: *pid,
            starttime_ticks: stat.starttime_ticks,
            create_time,
            cur_cputime,
            ppid,
            raw_comm,
            name,
            status,
            nice: stat.nice,
            num_threads,
            rss_bytes,
            invol_ctx: status_parsed.invol_ctx_switches,
        });
    }

    out
}

fn scan_proc_dir(
    proc_root: &Path,
    boot_time_sec: f64,
    clk_tck: f64,
    page_size: u64,
    need_invol: bool,
    prev_tracked: Option<&HashMap<(i64, u64), TrackedProc>>,
) -> Vec<RawProcSample> {
    let Ok(entries) = fs::read_dir(proc_root) else {
        return Vec::new();
    };
    let safe_tck = if clk_tck.is_finite() && clk_tck > 0.0 {
        clk_tck
    } else {
        100.0
    };
    let safe_page = page_size.max(1);

    let mut pids: Vec<(i64, String)> = Vec::with_capacity(512);
    for entry in entries.flatten() {
        let fname = entry.file_name();
        let Some(name_str) = fname.to_str() else {
            continue;
        };
        if name_str.is_empty() || !name_str.bytes().all(|b| b.is_ascii_digit()) {
            continue;
        }
        if let Ok(pid) = name_str.parse::<i64>() {
            pids.push((pid, name_str.to_owned()));
        }
    }

    let workers = if pids.len() >= 320 {
        4
    } else if pids.len() >= 160 {
        2
    } else {
        1
    };
    if workers == 1 {
        return scan_proc_chunk(
            proc_root,
            &pids,
            boot_time_sec,
            safe_tck,
            safe_page,
            need_invol,
            prev_tracked,
        );
    }

    let chunk_size = pids.len().div_ceil(workers);
    let chunks: Vec<&[(i64, String)]> = pids.chunks(chunk_size).collect();
    let mut results: Vec<Vec<RawProcSample>> = Vec::with_capacity(chunks.len());
    std::thread::scope(|s| {
        let mut handles = Vec::with_capacity(chunks.len().saturating_sub(1));
        for chunk in &chunks[1..] {
            handles.push(s.spawn(move || {
                scan_proc_chunk(
                    proc_root,
                    chunk,
                    boot_time_sec,
                    safe_tck,
                    safe_page,
                    need_invol,
                    prev_tracked,
                )
            }));
        }
        results.push(scan_proc_chunk(
            proc_root,
            chunks[0],
            boot_time_sec,
            safe_tck,
            safe_page,
            need_invol,
            prev_tracked,
        ));
        for h in handles {
            results.push(h.join().unwrap_or_default());
        }
    });
    let total_samples: usize = results.iter().map(|v| v.len()).sum();
    let mut merged = Vec::with_capacity(total_samples);
    for mut part in results {
        merged.append(&mut part);
    }
    merged
}

struct TickOutput {
    timestamp: f64,
    monotonic: f64,
    tick_seq: u64,
    delta_tick_count: u64,
    total_processes: u64,
    running_processes: u64,
    sleeping_processes: u64,
    zombie_processes: u64,
    uninterruptible_d_state_count: u64,
    process_data: Vec<(String, f64, f64)>,
    num_threads: Vec<u64>,
    invol_by_pid: Vec<(i64, f64, u64)>,
}

struct Layer2Record {
    pid: i64,
    starttime_ticks: u64,
    ppid: i64,
    name: String,
    status: &'static str,
    cpu_peak: f64,
    ram_peak: f64,
    open_fds: u64,
    cpu_score: f64,
    ram_score: f64,
}

struct Layer2StateRecord {
    pid: i64,
    create_time: f64,
    last_cputime: f64,
    timestamp: f64,
    cpu_samples: Vec<f64>,
    ram_samples: Vec<f64>,
}

struct FocusOsProcRecord {
    pid: i64,
    name: String,
    cpu_percent: f64,
    memory_rss_mb: f64,
}

#[derive(Clone)]
struct MonitorRecord {
    pid: i64,
    name: String,
    cpu: f64,
    cpu_normalized: f64,
    ram: f64,
    rss_bytes: u64,
    rss_mb: f64,
    rss_human: String,
    status: &'static str,
    create_time: f64,
    nice: i64,
    num_threads: u64,
}

#[pyclass]
pub struct RustProcScanner {
    proc_root: PathBuf,
    window_ticks: usize,
    total_cores: usize,
    clk_tck: f64,
    page_size: u64,
    state: Mutex<ScannerState>,
}

impl RustProcScanner {
    fn tick_core(&self, now: Option<f64>, collect_layer1_status: bool) -> TickOutput {
        let wall_now = wall_now_sec();
        let mut guard = self.state.lock().unwrap_or_else(|e| e.into_inner());

        if guard.total_system_ram <= 1 {
            guard.total_system_ram = read_total_ram_bytes(&self.proc_root);
        }
        if guard.boot_time_sec == 0.0 {
            guard.boot_time_sec = read_boot_time_sec(&self.proc_root);
        }
        let boot_time = guard.boot_time_sec;
        let total_ram = guard.total_system_ram.max(1) as f64;

        let samples = scan_proc_dir(
            &self.proc_root,
            boot_time,
            self.clk_tck,
            self.page_size,
            collect_layer1_status,
            Some(&guard.tracked),
        );
        let sample_mono = now.unwrap_or_else(monotonic_now_sec);

        let mut seen_keys: HashSet<(i64, u64)> = HashSet::with_capacity(samples.len());
        let mut had_any_delta = false;

        let mut total_processes: u64 = 0;
        let mut running_processes: u64 = 0;
        let mut sleeping_processes: u64 = 0;
        let mut zombie_processes: u64 = 0;
        let mut uninterruptible_d_state_count: u64 = 0;

        let mut process_data: Vec<(String, f64, f64)> = Vec::new();
        let mut num_threads_list: Vec<u64> = Vec::with_capacity(samples.len());
        let mut invol_by_pid: Vec<(i64, f64, u64)> = Vec::with_capacity(samples.len());

        for s in samples {
            total_processes += 1;
            match s.status {
                "running" => running_processes += 1,
                "sleeping" => sleeping_processes += 1,
                "zombie" => zombie_processes += 1,
                "disk-sleep" => uninterruptible_d_state_count += 1,
                _ => {}
            }

            let rss_mb = round_places((s.rss_bytes as f64) / (1024.0 * 1024.0), 3);
            let mem_pct = ((s.rss_bytes as f64) / total_ram) * 100.0;
            let key = (s.pid, s.starttime_ticks);
            seen_keys.insert(key);

            let cpu_pct = if let Some(tracker) = guard.tracked.get_mut(&key) {
                let dt = sample_mono - tracker.last_time;
                let pct = if dt > 0.0 {
                    let c = (((s.cur_cputime - tracker.last_cputime) / dt) * 100.0).max(0.0);
                    tracker.last_cputime = s.cur_cputime;
                    tracker.last_time = sample_mono;
                    tracker.last_cpu_percent = c;
                    if tracker.cpu_window.len() >= self.window_ticks {
                        tracker.cpu_window.pop_front();
                    }
                    tracker.cpu_window.push_back(c);
                    had_any_delta = true;
                    c
                } else {
                    tracker.last_cpu_percent
                };
                if tracker.ram_window.len() >= self.window_ticks {
                    tracker.ram_window.pop_front();
                }
                tracker.ram_window.push_back(rss_mb);
                tracker.ppid = s.ppid;
                tracker.raw_comm = s.raw_comm;
                tracker.name = if s.name.is_empty() {
                    "Unknown".to_string()
                } else {
                    s.name.clone()
                };
                tracker.status = s.status;
                tracker.nice = s.nice;
                tracker.num_threads = s.num_threads;
                tracker.rss_bytes = s.rss_bytes;
                tracker.rss_mb = rss_mb;
                tracker.memory_percent = mem_pct;
                pct
            } else {
                let mut ram_window = VecDeque::with_capacity(self.window_ticks);
                ram_window.push_back(rss_mb);
                guard.tracked.insert(
                    key,
                    TrackedProc {
                        pid: s.pid,
                        starttime_ticks: s.starttime_ticks,
                        create_time: s.create_time,
                        last_cputime: s.cur_cputime,
                        last_time: sample_mono,
                        last_cpu_percent: 0.0,
                        cpu_window: VecDeque::with_capacity(self.window_ticks),
                        ram_window,
                        ppid: s.ppid,
                        raw_comm: s.raw_comm,
                        name: if s.name.is_empty() {
                            "Unknown".to_string()
                        } else {
                            s.name.clone()
                        },
                        status: s.status,
                        nice: s.nice,
                        num_threads: s.num_threads,
                        rss_bytes: s.rss_bytes,
                        rss_mb,
                        memory_percent: mem_pct,
                    },
                );
                0.0
            };

            if collect_layer1_status && !is_excluded_process_name(&s.name) {
                let cpu_l1 = round_places(cpu_pct, 2);
                let mem_l1 = round_places(mem_pct, 2);
                if cpu_l1 > 0.5 || mem_l1 > 0.5 {
                    process_data.push((s.name, cpu_l1, mem_l1));
                }
                num_threads_list.push(s.num_threads);
                if let Some(invol) = s.invol_ctx {
                    invol_by_pid.push((s.pid, s.create_time, invol));
                }
            }
        }

        guard.tracked.retain(|k, _| seen_keys.contains(k));

        guard.tick_seq += 1;
        if guard.has_primed && had_any_delta {
            guard.delta_tick_count += 1;
        }
        guard.has_primed = true;

        TickOutput {
            timestamp: wall_now,
            monotonic: sample_mono,
            tick_seq: guard.tick_seq,
            delta_tick_count: guard.delta_tick_count,
            total_processes,
            running_processes,
            sleeping_processes,
            zombie_processes,
            uninterruptible_d_state_count,
            process_data,
            num_threads: num_threads_list,
            invol_by_pid,
        }
    }

    fn layer2_snapshot_core(
        &self,
        top_n: Option<usize>,
        include_top_ram_fds: bool,
    ) -> (Vec<Layer2Record>, Vec<Layer2Record>, Vec<Layer2StateRecord>) {
        let mut records: Vec<Layer2Record> = Vec::new();
        let mut states: Vec<Layer2StateRecord> = Vec::new();

        {
            let guard = self.state.lock().unwrap_or_else(|e| e.into_inner());
            records.reserve(guard.tracked.len());
            states.reserve(guard.tracked.len());

            for tracker in guard.tracked.values() {
                let (cpu_peak, cpu_score) = if !tracker.cpu_window.is_empty() {
                    let sum: f64 = tracker.cpu_window.iter().sum();
                    let avg = round_places(sum / (tracker.cpu_window.len() as f64), 2);
                    let peak = round_places(
                        tracker
                            .cpu_window
                            .iter()
                            .copied()
                            .fold(f64::NEG_INFINITY, f64::max),
                        2,
                    );
                    let score = round_places(0.6 * peak + 0.4 * avg, 2);
                    (peak, score)
                } else {
                    (0.0, 0.0)
                };

                let (ram_peak, ram_score) = if !tracker.ram_window.is_empty() {
                    let sum: f64 = tracker.ram_window.iter().sum();
                    let avg = round_places(sum / (tracker.ram_window.len() as f64), 3);
                    let peak = round_places(
                        tracker
                            .ram_window
                            .iter()
                            .copied()
                            .fold(f64::NEG_INFINITY, f64::max),
                        3,
                    );
                    let score = round_places(0.6 * peak + 0.4 * avg, 3);
                    (peak, score)
                } else {
                    let v = round_places(tracker.rss_mb, 3);
                    (v, v)
                };

                records.push(Layer2Record {
                    pid: tracker.pid,
                    starttime_ticks: tracker.starttime_ticks,
                    ppid: tracker.ppid,
                    name: tracker.name.clone(),
                    status: tracker.status,
                    cpu_peak,
                    ram_peak,
                    open_fds: 0,
                    cpu_score,
                    ram_score,
                });

                states.push(Layer2StateRecord {
                    pid: tracker.pid,
                    create_time: tracker.create_time,
                    last_cputime: tracker.last_cputime,
                    timestamp: tracker.last_time,
                    cpu_samples: tracker.cpu_window.iter().copied().collect(),
                    ram_samples: tracker.ram_window.iter().copied().collect(),
                });
            }
        }

        let mut cpu_indices: Vec<usize> = (0..records.len()).collect();
        cpu_indices.sort_by(|&a, &b| records[b].cpu_score.total_cmp(&records[a].cpu_score));

        let mut ram_indices: Vec<usize> = (0..records.len()).collect();
        ram_indices.sort_by(|&a, &b| records[b].ram_score.total_cmp(&records[a].ram_score));

        let limit = match top_n {
            Some(n) if n > 0 => n,
            _ => records.len(),
        };

        let mut top_cpu: Vec<Layer2Record> = cpu_indices
            .into_iter()
            .take(limit)
            .map(|idx| Layer2Record {
                pid: records[idx].pid,
                starttime_ticks: records[idx].starttime_ticks,
                ppid: records[idx].ppid,
                name: records[idx].name.clone(),
                status: records[idx].status,
                cpu_peak: records[idx].cpu_peak,
                ram_peak: records[idx].ram_peak,
                open_fds: 0,
                cpu_score: records[idx].cpu_score,
                ram_score: records[idx].ram_score,
            })
            .collect();

        let mut top_mem: Vec<Layer2Record> = ram_indices
            .into_iter()
            .take(limit)
            .map(|idx| Layer2Record {
                pid: records[idx].pid,
                starttime_ticks: records[idx].starttime_ticks,
                ppid: records[idx].ppid,
                name: records[idx].name.clone(),
                status: records[idx].status,
                cpu_peak: records[idx].cpu_peak,
                ram_peak: records[idx].ram_peak,
                open_fds: 0,
                cpu_score: records[idx].cpu_score,
                ram_score: records[idx].ram_score,
            })
            .collect();

        // Count /proc/<pid>/fd ONLY for top-5 RAM PIDs (verifying starttime_ticks identity)
        if include_top_ram_fds && !top_mem.is_empty() {
            let mut fds_by_pid: HashMap<i64, u64> = HashMap::with_capacity(5);
            let top5_count = top_mem.len().min(5);
            for rec in top_mem.iter_mut().take(top5_count) {
                let fds = count_pid_fds_verified(&self.proc_root, rec.pid, rec.starttime_ticks);
                rec.open_fds = fds;
                fds_by_pid.insert(rec.pid, fds);
            }
            for rec in &mut top_cpu {
                if let Some(&fds) = fds_by_pid.get(&rec.pid) {
                    rec.open_fds = fds;
                }
            }
        }

        (top_cpu, top_mem, states)
    }

    fn focusos_processes_core(&self, top_n: usize) -> Vec<FocusOsProcRecord> {
        let mut all_procs: Vec<FocusOsProcRecord> = {
            let guard = self.state.lock().unwrap_or_else(|e| e.into_inner());
            guard
                .tracked
                .values()
                .map(|tracker| {
                    let len = tracker.cpu_window.len();
                    let recent_count = len.min(2);
                    let cpu_pct = if recent_count > 0 {
                        let sum: f64 = tracker
                            .cpu_window
                            .iter()
                            .skip(len - recent_count)
                            .sum();
                        round_places(sum / (recent_count as f64), 2)
                    } else {
                        0.0
                    };
                    FocusOsProcRecord {
                        pid: tracker.pid,
                        name: tracker.name.clone(),
                        cpu_percent: cpu_pct,
                        memory_rss_mb: round_places(tracker.rss_mb, 3),
                    }
                })
                .collect()
        };

        if all_procs.is_empty() {
            return Vec::new();
        }

        let mut cpu_idx: Vec<usize> = (0..all_procs.len()).collect();
        cpu_idx.sort_by(|&a, &b| all_procs[b].cpu_percent.total_cmp(&all_procs[a].cpu_percent));

        let mut ram_idx: Vec<usize> = (0..all_procs.len()).collect();
        ram_idx.sort_by(|&a, &b| {
            all_procs[b]
                .memory_rss_mb
                .total_cmp(&all_procs[a].memory_rss_mb)
        });

        let mut seen: HashSet<i64> = HashSet::with_capacity(top_n * 2);
        let mut merged: Vec<FocusOsProcRecord> = Vec::with_capacity(top_n * 2);

        for idx in cpu_idx
            .into_iter()
            .take(top_n)
            .chain(ram_idx.into_iter().take(top_n))
        {
            let p = &all_procs[idx];
            if seen.insert(p.pid) {
                merged.push(FocusOsProcRecord {
                    pid: p.pid,
                    name: p.name.clone(),
                    cpu_percent: p.cpu_percent,
                    memory_rss_mb: p.memory_rss_mb,
                });
            }
        }
        // Explicitly drop all_procs to keep intent clear
        all_procs.clear();
        merged
    }

    fn prime_core(&self, now: Option<f64>) -> usize {
        let mut guard = self.state.lock().unwrap_or_else(|e| e.into_inner());
        guard.tracked.clear();
        if guard.total_system_ram <= 1 {
            guard.total_system_ram = read_total_ram_bytes(&self.proc_root);
        }
        if guard.boot_time_sec == 0.0 {
            guard.boot_time_sec = read_boot_time_sec(&self.proc_root);
        }
        let boot_time = guard.boot_time_sec;
        let total_ram = guard.total_system_ram.max(1) as f64;
        let samples = scan_proc_dir(
            &self.proc_root,
            boot_time,
            self.clk_tck,
            self.page_size,
            false,
            None,
        );
        let sample_mono = now.unwrap_or_else(monotonic_now_sec);

        for s in samples {
            let rss_mb = round_places((s.rss_bytes as f64) / (1024.0 * 1024.0), 3);
            let mem_pct = ((s.rss_bytes as f64) / total_ram) * 100.0;
            let key = (s.pid, s.starttime_ticks);
            guard.tracked.insert(
                key,
                TrackedProc {
                    pid: s.pid,
                    starttime_ticks: s.starttime_ticks,
                    create_time: s.create_time,
                    last_cputime: s.cur_cputime,
                    last_time: sample_mono,
                    last_cpu_percent: 0.0,
                    cpu_window: VecDeque::with_capacity(self.window_ticks),
                    ram_window: VecDeque::with_capacity(self.window_ticks),
                    ppid: s.ppid,
                    raw_comm: s.raw_comm,
                    name: if s.name.is_empty() {
                        format!("proc_{}", s.pid)
                    } else {
                        s.name
                    },
                    status: s.status,
                    nice: s.nice,
                    num_threads: s.num_threads,
                    rss_bytes: s.rss_bytes,
                    rss_mb,
                    memory_percent: mem_pct,
                },
            );
        }
        guard.has_primed = true;
        guard.tracked.len()
    }

    fn sample_monitor_core(
        &self,
        top_n: Option<usize>,
        now: Option<f64>,
    ) -> (Vec<MonitorRecord>, Vec<MonitorRecord>) {
        let mut guard = self.state.lock().unwrap_or_else(|e| e.into_inner());
        if guard.total_system_ram <= 1 {
            guard.total_system_ram = read_total_ram_bytes(&self.proc_root);
        }
        if guard.boot_time_sec == 0.0 {
            guard.boot_time_sec = read_boot_time_sec(&self.proc_root);
        }
        let boot_time = guard.boot_time_sec;
        let total_ram = guard.total_system_ram.max(1) as f64;
        let cores = self.total_cores.max(1) as f64;

        let samples = scan_proc_dir(
            &self.proc_root,
            boot_time,
            self.clk_tck,
            self.page_size,
            false,
            Some(&guard.tracked),
        );
        let sample_mono = now.unwrap_or_else(monotonic_now_sec);

        let mut seen_keys: HashSet<(i64, u64)> = HashSet::with_capacity(samples.len());
        let mut candidates: Vec<MonitorRecord> = Vec::with_capacity(samples.len());

        for s in samples {
            let key = (s.pid, s.starttime_ticks);
            seen_keys.insert(key);

            let cpu_pct = if let Some(tracker) = guard.tracked.get_mut(&key) {
                let dt = sample_mono - tracker.last_time;
                let pct = if dt > 0.0 {
                    round_places((((s.cur_cputime - tracker.last_cputime) / dt) * 100.0).max(0.0), 1)
                } else {
                    tracker.last_cpu_percent
                };
                tracker.last_cputime = s.cur_cputime;
                tracker.last_time = sample_mono;
                tracker.last_cpu_percent = pct;
                tracker.raw_comm = s.raw_comm;
                tracker.name = if s.name.is_empty() {
                    format!("proc_{}", s.pid)
                } else {
                    s.name.clone()
                };
                pct
            } else {
                guard.tracked.insert(
                    key,
                    TrackedProc {
                        pid: s.pid,
                        starttime_ticks: s.starttime_ticks,
                        create_time: s.create_time,
                        last_cputime: s.cur_cputime,
                        last_time: sample_mono,
                        last_cpu_percent: 0.0,
                        cpu_window: VecDeque::with_capacity(self.window_ticks),
                        ram_window: VecDeque::with_capacity(self.window_ticks),
                        ppid: s.ppid,
                        raw_comm: s.raw_comm,
                        name: if s.name.is_empty() {
                            format!("proc_{}", s.pid)
                        } else {
                            s.name.clone()
                        },
                        status: s.status,
                        nice: s.nice,
                        num_threads: s.num_threads,
                        rss_bytes: s.rss_bytes,
                        rss_mb: round_places((s.rss_bytes as f64) / (1024.0 * 1024.0), 2),
                        memory_percent: round_places(((s.rss_bytes as f64) / total_ram) * 100.0, 2),
                    },
                );
                0.0
            };

            let cpu_normalized = round_places(cpu_pct / cores, 2);
            let rss_mb = round_places((s.rss_bytes as f64) / (1024.0 * 1024.0), 2);
            let mem_pct = round_places(((s.rss_bytes as f64) / total_ram) * 100.0, 2);
            let name = if s.name.is_empty() {
                format!("proc_{}", s.pid)
            } else {
                s.name
            };

            candidates.push(MonitorRecord {
                pid: s.pid,
                name,
                cpu: cpu_pct,
                cpu_normalized,
                ram: mem_pct,
                rss_bytes: s.rss_bytes,
                rss_mb,
                rss_human: format_bytes_human(s.rss_bytes),
                status: s.status,
                create_time: s.create_time,
                nice: s.nice,
                num_threads: s.num_threads,
            });
        }

        guard.tracked.retain(|k, _| seen_keys.contains(k));
        guard.has_primed = true;

        candidates.sort_by(|a, b| {
            b.cpu
                .total_cmp(&a.cpu)
                .then_with(|| b.ram.total_cmp(&a.ram))
        });

        let selected = match top_n {
            Some(n) if n > 0 => candidates.iter().take(n).cloned().collect(),
            _ => candidates.clone(),
        };

        (selected, candidates)
    }
}

fn layer2_record_to_pydict<'py>(py: Python<'py>, rec: &Layer2Record) -> PyResult<Bound<'py, PyDict>> {
    let d = PyDict::new(py);
    d.set_item("pid", rec.pid)?;
    d.set_item("ppid", rec.ppid)?;
    d.set_item("name", &rec.name)?;
    d.set_item("status", rec.status)?;
    d.set_item("cpu_peak", rec.cpu_peak)?;
    d.set_item("ram_peak", rec.ram_peak)?;
    d.set_item("open_fds", rec.open_fds)?;
    d.set_item("cpu_score", rec.cpu_score)?;
    d.set_item("ram_score", rec.ram_score)?;
    Ok(d)
}

fn monitor_record_to_pydict<'py>(
    py: Python<'py>,
    rec: &MonitorRecord,
    iso_timestamp: &str,
) -> PyResult<Bound<'py, PyDict>> {
    let d = PyDict::new(py);
    d.set_item("pid", rec.pid)?;
    d.set_item("name", &rec.name)?;
    d.set_item("cpu", rec.cpu)?;
    d.set_item("cpu_percent", rec.cpu)?;
    d.set_item("cpu_normalized", rec.cpu_normalized)?;
    d.set_item("ram", rec.ram)?;
    d.set_item("memory_percent", rec.ram)?;
    d.set_item("rss_bytes", rec.rss_bytes)?;
    d.set_item("rss_mb", rec.rss_mb)?;
    d.set_item("memory_rss_mb", rec.rss_mb)?;
    d.set_item("rss_human", &rec.rss_human)?;
    d.set_item("status", rec.status)?;
    d.set_item("create_time", rec.create_time)?;
    d.set_item("timestamp", iso_timestamp)?;
    d.set_item("nice", rec.nice)?;
    d.set_item("num_threads", rec.num_threads)?;
    d.set_item("is_valid", true)?;
    Ok(d)
}

#[pymethods]
impl RustProcScanner {
    #[new]
    #[pyo3(signature = (
        proc_root="/proc",
        window_ticks=5,
        total_cores=1,
        total_system_ram=0,
        clk_tck=100.0,
        page_size=4096
    ))]
    fn new(
        proc_root: &str,
        window_ticks: usize,
        total_cores: usize,
        total_system_ram: u64,
        clk_tck: f64,
        page_size: u64,
    ) -> Self {
        let p_root = PathBuf::from(proc_root);
        let ram = if total_system_ram > 1 {
            total_system_ram
        } else {
            read_total_ram_bytes(&p_root)
        };
        let btime = read_boot_time_sec(&p_root);
        Self {
            proc_root: p_root,
            window_ticks: window_ticks.max(1),
            total_cores: total_cores.max(1),
            clk_tck: if clk_tck.is_finite() && clk_tck > 0.0 {
                clk_tck
            } else {
                100.0
            },
            page_size: page_size.max(1),
            state: Mutex::new(ScannerState::new(btime, ram)),
        }
    }

    #[pyo3(signature = (now=None, collect_layer1_status=true))]
    fn tick(
        &self,
        py: Python<'_>,
        now: Option<f64>,
        collect_layer1_status: bool,
    ) -> PyResult<Py<PyDict>> {
        let out = py.allow_threads(|| self.tick_core(now, collect_layer1_status));

        let d = PyDict::new(py);
        d.set_item("timestamp", out.timestamp)?;
        d.set_item("monotonic", out.monotonic)?;
        d.set_item("tick_seq", out.tick_seq)?;
        d.set_item("delta_tick_count", out.delta_tick_count)?;
        d.set_item("total_processes", out.total_processes)?;
        d.set_item("running_processes", out.running_processes)?;
        d.set_item("sleeping_processes", out.sleeping_processes)?;
        d.set_item("zombie_processes", out.zombie_processes)?;
        d.set_item(
            "uninterruptible_d_state_count",
            out.uninterruptible_d_state_count,
        )?;

        let pdata_list = PyList::empty(py);
        for (name, cpu_l1, mem_l1) in &out.process_data {
            let tup = PyTuple::new(
                py,
                &[
                    name.into_pyobject(py)?.into_any(),
                    cpu_l1.into_pyobject(py)?.into_any(),
                    mem_l1.into_pyobject(py)?.into_any(),
                ],
            )?;
            pdata_list.append(tup)?;
        }
        d.set_item("process_data", pdata_list)?;
        d.set_item("num_threads", PyList::new(py, &out.num_threads)?)?;

        let invol_dict = PyDict::new(py);
        for (pid, ct, cnt) in &out.invol_by_pid {
            let key = PyTuple::new(
                py,
                &[
                    pid.into_pyobject(py)?.into_any(),
                    ct.into_pyobject(py)?.into_any(),
                ],
            )?;
            invol_dict.set_item(key, *cnt)?;
        }
        d.set_item("invol_by_pid", invol_dict)?;

        Ok(d.unbind())
    }

    #[pyo3(signature = (top_n=Some(15), include_top_ram_fds=true))]
    fn get_layer2_snapshot(
        &self,
        py: Python<'_>,
        top_n: Option<usize>,
        include_top_ram_fds: bool,
    ) -> PyResult<(Py<PyList>, Py<PyList>, Py<PyDict>)> {
        let (top_cpu, top_mem, states) =
            py.allow_threads(|| self.layer2_snapshot_core(top_n, include_top_ram_fds));

        let cpu_list = PyList::empty(py);
        for rec in &top_cpu {
            cpu_list.append(layer2_record_to_pydict(py, rec)?)?;
        }

        let mem_list = PyList::empty(py);
        for rec in &top_mem {
            mem_list.append(layer2_record_to_pydict(py, rec)?)?;
        }

        let states_dict = PyDict::new(py);
        for st in &states {
            let key = PyTuple::new(
                py,
                &[
                    st.pid.into_pyobject(py)?.into_any(),
                    st.create_time.into_pyobject(py)?.into_any(),
                ],
            )?;
            let val = PyDict::new(py);
            val.set_item("last_cputime", st.last_cputime)?;
            val.set_item("timestamp", st.timestamp)?;
            val.set_item("cpu_samples", PyList::new(py, &st.cpu_samples)?)?;
            val.set_item("ram_samples", PyList::new(py, &st.ram_samples)?)?;
            states_dict.set_item(key, val)?;
        }

        Ok((cpu_list.unbind(), mem_list.unbind(), states_dict.unbind()))
    }

    #[pyo3(signature = (top_n=20))]
    fn get_focusos_processes(&self, py: Python<'_>, top_n: usize) -> PyResult<Py<PyList>> {
        let procs = py.allow_threads(|| self.focusos_processes_core(top_n));
        let out = PyList::empty(py);
        for p in &procs {
            let d = PyDict::new(py);
            d.set_item("pid", p.pid)?;
            d.set_item("name", &p.name)?;
            d.set_item("cpu_percent", p.cpu_percent)?;
            d.set_item("memory_rss_mb", p.memory_rss_mb)?;
            out.append(d)?;
        }
        Ok(out.unbind())
    }

    #[pyo3(signature = (now=None))]
    fn prime(&self, py: Python<'_>, now: Option<f64>) -> usize {
        py.allow_threads(|| self.prime_core(now))
    }

    #[pyo3(signature = (top_n=Some(25), now=None, iso_timestamp=""))]
    fn sample_monitor(
        &self,
        py: Python<'_>,
        top_n: Option<usize>,
        now: Option<f64>,
        iso_timestamp: &str,
    ) -> PyResult<(Py<PyList>, Py<PyList>)> {
        let (selected, all_candidates) =
            py.allow_threads(|| self.sample_monitor_core(top_n, now));

        let sel_list = PyList::empty(py);
        for rec in &selected {
            sel_list.append(monitor_record_to_pydict(py, rec, iso_timestamp)?)?;
        }
        let all_list = PyList::empty(py);
        for rec in &all_candidates {
            all_list.append(monitor_record_to_pydict(py, rec, iso_timestamp)?)?;
        }
        Ok((sel_list.unbind(), all_list.unbind()))
    }

    fn reset(&self, py: Python<'_>) {
        py.allow_threads(|| {
            let mut guard = self.state.lock().unwrap_or_else(|e| e.into_inner());
            guard.reset();
        });
    }

    fn tracked_count(&self, py: Python<'_>) -> usize {
        py.allow_threads(|| {
            let guard = self.state.lock().unwrap_or_else(|e| e.into_inner());
            guard.tracked.len()
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn make_temp_proc(label: &str) -> PathBuf {
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let dir = std::env::temp_dir().join(format!("focusos_proc_scan_{}_{}", label, nanos));
        fs::create_dir_all(&dir).unwrap();
        fs::write(dir.join("stat"), "cpu  10 0 5 100 0 0 0 0 0 0\nbtime 1700000000\n").unwrap();
        fs::write(dir.join("meminfo"), "MemTotal:       16777216 kB\n").unwrap();
        dir
    }

    #[allow(clippy::too_many_arguments)]
    fn write_fake_pid(
        proc_root: &Path,
        pid: i64,
        comm: &str,
        state: char,
        ppid: i64,
        utime: u64,
        stime: u64,
        nice: i64,
        threads: u64,
        starttime: u64,
        vm_rss_kb: u64,
        invol_ctx: u64,
        num_fds: usize,
    ) {
        let pid_dir = proc_root.join(pid.to_string());
        fs::create_dir_all(pid_dir.join("fd")).unwrap();
        // Clear any previous fds
        if let Ok(entries) = fs::read_dir(pid_dir.join("fd")) {
            for e in entries.flatten() {
                let _ = fs::remove_file(e.path());
            }
        }
        for fd in 0..num_fds {
            fs::write(pid_dir.join("fd").join(fd.to_string()), "").unwrap();
        }
        let stat_line = format!(
            "{} ({}) {} {} 1 1 0 -1 4194304 10 0 0 0 {} {} 0 0 20 {} {} 0 {} 1048576 {} 18446744073709551615\n",
            pid,
            comm,
            state,
            ppid,
            utime,
            stime,
            nice,
            threads,
            starttime,
            vm_rss_kb / 4
        );
        fs::write(pid_dir.join("stat"), stat_line).unwrap();

        let status_body = format!(
            "Name:\t{}\nState:\t{} (running)\nPPid:\t{}\nVmRSS:\t{} kB\nThreads:\t{}\nvoluntary_ctxt_switches:\t5\nnonvoluntary_ctxt_switches:\t{}\n",
            comm, state, ppid, vm_rss_kb, threads, invol_ctx
        );
        fs::write(pid_dir.join("status"), status_body).unwrap();
    }

    #[test]
    fn test_parse_stat_with_nested_parentheses_and_spaces() {
        let raw = "4242 (Web Content (1) ) R 1234 10 10 0 -1 4194304 10 0 0 0 150 50 0 0 20 -5 8 0 98765 2097152 256 0\n";
        let parsed = parse_pid_stat_str(raw).expect("valid stat line");
        assert_eq!(parsed.comm, "Web Content (1) ");
        assert_eq!(parsed.state_char, 'R');
        assert_eq!(parsed.ppid, 1234);
        assert_eq!(parsed.utime, 150);
        assert_eq!(parsed.stime, 50);
        assert_eq!(parsed.nice, -5);
        assert_eq!(parsed.num_threads, 8);
        assert_eq!(parsed.starttime_ticks, 98765);
        assert_eq!(parsed.rss_pages, 256);
    }

    #[test]
    fn test_pid_reuse_resets_cpu_and_rolling_peaks() {
        let proc_root = make_temp_proc("pid_reuse");
        let scanner = RustProcScanner::new(
            proc_root.to_str().unwrap(),
            5,
            4,
            16 * 1024 * 1024 * 1024,
            100.0,
            4096,
        );

        // Old PID 5000 with starttime=1000
        write_fake_pid(&proc_root, 5000, "old_burner", 'R', 1, 5000, 0, 0, 2, 1000, 512 * 1024, 10, 8);
        let t0 = scanner.tick_core(Some(10.0), true);
        assert_eq!(t0.total_processes, 1);

        // +100 jiffies (1.0s CPU) over 1.0s wall -> 100.0%
        write_fake_pid(&proc_root, 5000, "old_burner", 'R', 1, 5100, 0, 0, 2, 1000, 512 * 1024, 25, 8);
        let t1 = scanner.tick_core(Some(11.0), true);
        assert_eq!(t1.delta_tick_count, 1);

        let (top_cpu, _, _) = scanner.layer2_snapshot_core(Some(5), false);
        assert_eq!(top_cpu[0].name, "old_burner");
        assert!((top_cpu[0].cpu_peak - 100.0).abs() < 1e-6);

        // PID 5000 reused with starttime=2500 -> must reset CPU baseline & RAM window!
        write_fake_pid(&proc_root, 5000, "new_helper", 'S', 1, 5, 0, 0, 1, 2500, 32 * 1024, 2, 4);
        let _ = scanner.tick_core(Some(12.0), true);
        let (top_cpu_r, top_mem_r, states_r) = scanner.layer2_snapshot_core(Some(5), false);
        assert_eq!(states_r.len(), 1);
        assert_eq!(top_cpu_r[0].name, "new_helper");
        assert_eq!(top_cpu_r[0].cpu_peak, 0.0);
        assert!((top_mem_r[0].ram_peak - 32.0).abs() < 1e-3);

        // Next 1.0s tick: +12 jiffies -> 12.0%
        write_fake_pid(&proc_root, 5000, "new_helper", 'S', 1, 17, 0, 0, 1, 2500, 32 * 1024, 4, 4);
        let _ = scanner.tick_core(Some(13.0), true);
        let (top_cpu_after, _, _) = scanner.layer2_snapshot_core(Some(5), false);
        assert!((top_cpu_after[0].cpu_peak - 12.0).abs() < 1e-6);

        let _ = fs::remove_dir_all(&proc_root);
    }

    #[test]
    fn test_top5_only_fd_counting_and_exclusions() {
        let proc_root = make_temp_proc("top5_fds");
        let scanner = RustProcScanner::new(
            proc_root.to_str().unwrap(),
            5,
            4,
            16 * 1024 * 1024 * 1024,
            100.0,
            4096,
        );

        for i in 0..10 {
            let pid = 2000 + i as i64;
            let name = if i == 0 {
                "cognios_daemon".to_string()
            } else {
                format!("worker_{}", i)
            };
            write_fake_pid(
                &proc_root,
                pid,
                &name,
                'R',
                1,
                100 + i as u64 * 10,
                0,
                0,
                3,
                500 + i as u64,
                (100 + i as u64 * 50) * 1024,
                10,
                7 + i,
            );
        }

        let snap = scanner.tick_core(Some(100.0), true);
        assert_eq!(snap.total_processes, 10);
        // cognios_daemon excluded from num_threads & process_data
        assert_eq!(snap.num_threads.len(), 9);
        assert!(!snap.process_data.iter().any(|(n, _, _)| n == "cognios_daemon"));

        let (_top_cpu, top_mem, _) = scanner.layer2_snapshot_core(Some(10), true);
        assert_eq!(top_mem.len(), 10);
        // Only top-5 RAM PIDs have open_fds > 0; ranks 5..10 must be 0
        for rec in top_mem.iter().take(5) {
            assert!(rec.open_fds > 0);
        }
        for rec in top_mem.iter().skip(5) {
            assert_eq!(rec.open_fds, 0);
        }

        let _ = fs::remove_dir_all(&proc_root);
    }

    #[test]
    fn test_cached_cmdline_invalidation_and_chunked_scan() {
        let proc_root = make_temp_proc("chunked_cmdline");
        let scanner = RustProcScanner::new(
            proc_root.to_str().unwrap(),
            5,
            4,
            16 * 1024 * 1024 * 1024,
            100.0,
            4096,
        );

        // Create 170 fake PIDs to exercise multi-worker chunked scanning (>= 160 threshold)
        for i in 0..170 {
            let pid = 6000 + i as i64;
            write_fake_pid(
                &proc_root,
                pid,
                &format!("worker_{}", i),
                'S',
                1,
                10,
                0,
                0,
                1,
                100 + i as u64,
                16 * 1024,
                5,
                0,
            );
        }
        // Give PID 6000 a 15-char comm resolved via cmdline
        write_fake_pid(
            &proc_root,
            6000,
            "chrome_crashpad",
            'S',
            1,
            10,
            0,
            0,
            2,
            100,
            64 * 1024,
            15,
            0,
        );
        fs::write(
            proc_root.join("6000").join("cmdline"),
            b"/opt/google/chrome/chrome_crashpad_handler\0",
        )
        .unwrap();

        let snap1 = scanner.tick_core(Some(10.0), true);
        assert_eq!(snap1.total_processes, 170);
        // chrome_crashpad_handler resolved & excluded -> 169 non-excluded num_threads entries
        assert_eq!(snap1.num_threads.len(), 169);

        // Verify cmdline cache invalidates when raw_comm changes on same (pid, starttime)
        write_fake_pid(
            &proc_root,
            6000,
            "custom_worker_1",
            'R',
            1,
            25,
            0,
            0,
            2,
            100,
            64 * 1024,
            20,
            0,
        );
        fs::write(
            proc_root.join("6000").join("cmdline"),
            b"/usr/bin/custom_worker_1_daemon\0",
        )
        .unwrap();
        let snap2 = scanner.tick_core(Some(11.0), true);
        assert_eq!(snap2.num_threads.len(), 170);
        let focus = scanner.focusos_processes_core(200);
        assert!(focus.iter().any(|p| p.pid == 6000 && p.name == "custom_worker_1_daemon"));

        let _ = fs::remove_dir_all(&proc_root);
    }
}
