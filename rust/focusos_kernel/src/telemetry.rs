use std::collections::HashMap;
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex, RwLock};
use std::thread;
use std::time::{Duration, Instant};

use once_cell::sync::Lazy;
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyList};

use crate::round_places;

const DISK_SECTOR_SIZE: u64 = 512;
#[cfg(test)]
const SWAP_PAGE_BYTES: u64 = 4096;
const CPU_STALE_THRESHOLD_SEC: f64 = 4.0;

static PROCESS_MONO_EPOCH: Lazy<Instant> = Lazy::new(Instant::now);

#[inline]
fn monotonic_now_sec() -> f64 {
    PROCESS_MONO_EPOCH.elapsed().as_secs_f64()
}

#[derive(Clone, Debug, Default)]
struct CpuStatParsed {
    // Raw jiffies for exact SystemCpuMonitor delta math
    host_user: f64,   // user + nice
    host_system: f64, // system + irq + softirq
    host_idle: f64,   // idle
    host_iowait: f64, // iowait
    host_busy: f64,   // user + nice + system + irq + softirq + steal
    host_total: f64,  // idle + iowait + busy
    cores: Vec<(f64, f64)>, // (total, busy) per core

    // Seconds (jiffies / clk_tck) matching psutil.cpu_times()
    user_sec: f64,
    system_sec: f64,
    idle_sec: f64,
    iowait_sec: Option<f64>,
    busy_sec: f64,  // user_sec + system_sec
    total_sec: f64, // sum of non-guest fields in seconds

    ctx_switches: Option<u64>,
    procs_running: Option<u64>,
}

#[derive(Clone, Debug, Default)]
struct MemInfoParsed {
    total: Option<u64>,
    available: Option<u64>,
    used: Option<u64>,
    cached: Option<u64>,
    buffers: Option<u64>,
    percent: Option<f64>,
    swap_percent: Option<f64>,
}

#[derive(Clone, Debug, Default)]
struct DiskStatsParsed {
    read_count: u64,
    write_count: u64,
    read_bytes: u64,
    write_bytes: u64,
    read_time: u64,
    write_time: u64,
    present: bool,
}

#[derive(Clone, Debug, Default)]
struct NetDevParsed {
    bytes_sent: u64,
    bytes_recv: u64,
    packets_sent: u64,
    packets_recv: u64,
    errs: u64,
    drops: u64,
    present: bool,
}

#[derive(Clone, Debug, Default)]
pub(crate) struct Layer1ProcSnapshot {
    pub(crate) seq: u64,
    pub(crate) captured_mono: f64,

    // CPU
    pub(crate) cpu_usage_percent: f64,
    pub(crate) cpu_sample_valid: bool,
    pub(crate) cpu_sample_interval: f64,
    pub(crate) cpu_user_percent: f64,
    pub(crate) cpu_system_percent: f64,
    pub(crate) cpu_idle_percent: f64,
    pub(crate) per_core_percent: Vec<f64>,
    pub(crate) cpu_current_freq: Option<f64>,
    pub(crate) cpu_user_time: Option<f64>,
    pub(crate) cpu_system_time: Option<f64>,
    pub(crate) cpu_idle_time: Option<f64>,
    pub(crate) cpu_iowait_time: Option<f64>,
    pub(crate) cpu_busy_time: Option<f64>,
    pub(crate) cpu_ctx_switches: Option<u64>,
    pub(crate) cpu_iowait_percent: Option<f64>,
    pub(crate) nr_running_per_core: Option<f64>,

    // Memory & Swap
    pub(crate) memory_total: Option<u64>,
    pub(crate) memory_percent: Option<f64>,
    pub(crate) memory_used: Option<u64>,
    pub(crate) memory_available: Option<u64>,
    pub(crate) memory_cached: Option<u64>,
    pub(crate) memory_buffers: Option<u64>,
    pub(crate) swap_percent: Option<f64>,
    pub(crate) swap_sin: Option<u64>,
    pub(crate) swap_sout: Option<u64>,
    pub(crate) swap_out_rate: Option<f64>,

    // Disk
    pub(crate) disk_read: Option<f64>,
    pub(crate) disk_write: Option<f64>,
    pub(crate) disk_read_time: Option<u64>,
    pub(crate) disk_write_time: Option<u64>,
    pub(crate) io_latency: Option<f64>,

    // Network
    pub(crate) net_rate_mb_s: Option<f64>,
    pub(crate) net_in_mbps: Option<f64>,
    pub(crate) net_out_mbps: Option<f64>,
    pub(crate) net_bytes_sent: Option<u64>,
    pub(crate) net_bytes_received: Option<u64>,
    pub(crate) net_packets_sent: Option<u64>,
    pub(crate) net_packets_received: Option<u64>,
    pub(crate) net_errs: Option<u64>,
    pub(crate) net_drops: Option<u64>,

    // Load
    pub(crate) load_avg1: Option<f64>,
    pub(crate) load_avg5: Option<f64>,
    pub(crate) load_avg15: Option<f64>,

    // PSI
    pub(crate) cpu_psi_some_avg10: Option<f64>,
    pub(crate) memory_psi_some_avg10: Option<f64>,
    pub(crate) memory_psi_full_avg10: Option<f64>,
    pub(crate) io_psi_some_avg10: Option<f64>,
    pub(crate) io_psi_full_avg10: Option<f64>,

    // OS Doctor / FocusOS kernel counters & rates
    pub(crate) involuntary_context_switch_rate: Option<f64>,
    pub(crate) direct_reclaim_rate: Option<f64>,
    pub(crate) major_page_fault_rate: Option<f64>,
    pub(crate) system_open_fds: Option<u64>,
    pub(crate) thermal_throttling_events: Option<f64>,
    pub(crate) tcp_retrans_rate: Option<f64>,
    pub(crate) udp_tcp_ratio: Option<f64>,
}

#[derive(Default)]
struct Layer1DeltaState {
    last_time: Option<f64>,
    last_cpu_stat: Option<(f64, CpuStatParsed)>,
    last_cpu_sample: Option<(f64, f64, f64, f64, Vec<f64>)>, // (cpu, user, sys, idle, per_core)
    last_cpu_iowait: Option<f64>,
    last_cpu_total: Option<f64>,
    last_swap_sout: Option<u64>,
    last_disk_read_bytes: Option<u64>,
    last_disk_write_bytes: Option<u64>,
    last_disk_read_count: Option<u64>,
    last_disk_write_count: Option<u64>,
    last_disk_read_time: Option<u64>,
    last_disk_write_time: Option<u64>,
    last_net_bytes_sent: Option<u64>,
    last_net_bytes_recv: Option<u64>,
    last_allocstall: Option<u64>,
    last_pgmajfault: Option<u64>,
    last_tcp_retrans: Option<u64>,
    last_throttle: Option<u64>,
    last_invol_by_pid: Option<HashMap<(i64, u64), u64>>,
}

struct SnapshotStore {
    state: Mutex<Layer1DeltaState>,
    latest: RwLock<Option<Arc<Layer1ProcSnapshot>>>,
    seq: AtomicU64,
}

impl SnapshotStore {
    fn new() -> Self {
        Self {
            state: Mutex::new(Layer1DeltaState::default()),
            latest: RwLock::new(None),
            seq: AtomicU64::new(0),
        }
    }

    fn reset(&self) {
        if let Ok(mut guard) = self.state.lock() {
            *guard = Layer1DeltaState::default();
        }
        if let Ok(mut snap_guard) = self.latest.write() {
            *snap_guard = None;
        }
    }

    fn get_cached(&self, max_age_sec: Option<f64>, now_mono: f64) -> Option<Arc<Layer1ProcSnapshot>> {
        let guard = self.latest.read().ok()?;
        let arc = guard.as_ref()?.clone();
        if let Some(max_age) = max_age_sec {
            if (now_mono - arc.captured_mono) > max_age {
                return None;
            }
        }
        Some(arc)
    }

    fn publish(&self, mut snap: Layer1ProcSnapshot) -> Arc<Layer1ProcSnapshot> {
        let next_seq = self.seq.fetch_add(1, Ordering::AcqRel) + 1;
        snap.seq = next_seq;
        let arc = Arc::new(snap);
        if let Ok(mut guard) = self.latest.write() {
            *guard = Some(arc.clone());
        }
        arc
    }
}

static GLOBAL_STORE: Lazy<SnapshotStore> = Lazy::new(SnapshotStore::new);

// ---------------------------------------------------------------------------
// Pure-Rust /proc and /sys parsers
// ---------------------------------------------------------------------------

fn parse_proc_stat(proc_root: &Path, clk_tck: f64) -> Option<CpuStatParsed> {
    let content = fs::read_to_string(proc_root.join("stat")).ok()?;
    let mut out = CpuStatParsed::default();
    let mut found_cpu = false;
    let safe_tck = if clk_tck.is_finite() && clk_tck > 0.0 {
        clk_tck
    } else {
        100.0
    };

    for line in content.lines() {
        let mut it = line.split_whitespace();
        let Some(tag) = it.next() else {
            continue;
        };
        if tag == "cpu" {
            let vals: Vec<f64> = it
                .take(10)
                .filter_map(|tok| tok.parse::<f64>().ok())
                .collect();
            if vals.len() >= 4 {
                let user = vals[0];
                let nice = vals.get(1).copied().unwrap_or(0.0);
                let system = vals[2];
                let idle = vals[3];
                let iowait_opt = vals.get(4).copied();
                let iowait = iowait_opt.unwrap_or(0.0);
                let irq = vals.get(5).copied().unwrap_or(0.0);
                let softirq = vals.get(6).copied().unwrap_or(0.0);
                let steal = vals.get(7).copied().unwrap_or(0.0);

                out.host_user = user + nice;
                out.host_system = system + irq + softirq;
                out.host_idle = idle;
                out.host_iowait = iowait;
                out.host_busy = out.host_user + out.host_system + steal;
                out.host_total = idle + iowait + out.host_busy;

                out.user_sec = user / safe_tck;
                out.system_sec = system / safe_tck;
                out.idle_sec = idle / safe_tck;
                out.iowait_sec = iowait_opt.map(|v| v / safe_tck);
                out.busy_sec = out.user_sec + out.system_sec;
                // guest/guest_nice are already inside user/nice
                out.total_sec = (user + nice + system + idle + iowait + irq + softirq + steal) / safe_tck;
                found_cpu = true;
            }
        } else if let Some(suffix) = tag.strip_prefix("cpu") {
            if !suffix.is_empty() && suffix.bytes().all(|b| b.is_ascii_digit()) {
                let vals: Vec<f64> = it
                    .take(10)
                    .filter_map(|tok| tok.parse::<f64>().ok())
                    .collect();
                if vals.len() >= 4 {
                    let c_user = vals[0] + vals.get(1).copied().unwrap_or(0.0);
                    let c_sys = vals[2]
                        + vals.get(5).copied().unwrap_or(0.0)
                        + vals.get(6).copied().unwrap_or(0.0);
                    let c_idle = vals[3] + vals.get(4).copied().unwrap_or(0.0);
                    let c_busy = c_user + c_sys + vals.get(7).copied().unwrap_or(0.0);
                    out.cores.push((c_idle + c_busy, c_busy));
                }
            }
        } else if tag == "ctxt" {
            if let Some(tok) = it.next() {
                if let Ok(v) = tok.parse::<u64>() {
                    out.ctx_switches = Some(v);
                }
            }
        } else if tag == "procs_running" {
            if let Some(tok) = it.next() {
                if let Ok(v) = tok.parse::<u64>() {
                    out.procs_running = Some(v);
                }
            }
        }
    }

    if found_cpu {
        Some(out)
    } else {
        None
    }
}

fn parse_psi(proc_root: &Path, resource: &str) -> (Option<f64>, Option<f64>) {
    let path = proc_root.join("pressure").join(resource);
    let Ok(content) = fs::read_to_string(path) else {
        return (None, None);
    };
    let mut some_val = None;
    let mut full_val = None;
    for line in content.lines() {
        let mut parts = line.split_whitespace();
        let Some(kind) = parts.next() else {
            continue;
        };
        for tok in parts {
            if let Some(num_str) = tok.strip_prefix("avg10=") {
                if let Ok(val) = num_str.parse::<f64>() {
                    if kind == "some" {
                        some_val = Some(val);
                    } else if kind == "full" {
                        full_val = Some(val);
                    }
                }
            }
        }
    }
    (some_val, full_val)
}

fn parse_vmstat(
    proc_root: &Path,
    swap_page_bytes: u64,
) -> (Option<u64>, Option<u64>, Option<u64>, Option<u64>) {
    let Ok(content) = fs::read_to_string(proc_root.join("vmstat")) else {
        return (None, None, None, None);
    };
    let page_bytes = swap_page_bytes.max(1);
    let mut allocstall: Option<u64> = None;
    let mut pgmajfault: Option<u64> = None;
    let mut pswpin: Option<u64> = None;
    let mut pswpout: Option<u64> = None;

    for line in content.lines() {
        let mut it = line.split_whitespace();
        let (Some(k), Some(v_str)) = (it.next(), it.next()) else {
            continue;
        };
        if k.starts_with("allocstall") {
            if let Ok(v) = v_str.parse::<u64>() {
                allocstall = Some(allocstall.unwrap_or(0).saturating_add(v));
            }
        } else if k == "pgmajfault" {
            if let Ok(v) = v_str.parse::<u64>() {
                pgmajfault = Some(v);
            }
        } else if k == "pswpin" {
            if let Ok(v) = v_str.parse::<u64>() {
                pswpin = Some(v.saturating_mul(page_bytes));
            }
        } else if k == "pswpout" {
            if let Ok(v) = v_str.parse::<u64>() {
                pswpout = Some(v.saturating_mul(page_bytes));
            }
        }
    }

    (allocstall, pgmajfault, pswpin, pswpout)
}

fn parse_tcp_retrans(proc_root: &Path) -> Option<u64> {
    let content = fs::read_to_string(proc_root.join("net").join("snmp")).ok()?;
    let mut tcp_lines = content
        .lines()
        .filter(|l| l.starts_with("Tcp:"))
        .map(|l| l.split_whitespace().collect::<Vec<&str>>());
    let header = tcp_lines.next()?;
    let values = tcp_lines.next()?;
    let idx = header.iter().position(|&col| col == "RetransSegs")?;
    values.get(idx)?.parse::<u64>().ok()
}

fn parse_system_open_fds(proc_root: &Path) -> Option<u64> {
    let content = fs::read_to_string(proc_root.join("sys").join("fs").join("file-nr")).ok()?;
    content.split_whitespace().next()?.parse::<u64>().ok()
}

fn count_proc_net_sockets(path: &Path) -> Option<u64> {
    let content = fs::read_to_string(path).ok()?;
    let non_empty = content.lines().filter(|l| !l.trim().is_empty()).count() as u64;
    Some(non_empty.saturating_sub(1))
}

fn parse_udp_tcp_ratio(proc_root: &Path) -> Option<f64> {
    let net_dir = proc_root.join("net");
    let tcp4 = count_proc_net_sockets(&net_dir.join("tcp"));
    let tcp6 = count_proc_net_sockets(&net_dir.join("tcp6"));
    let udp4 = count_proc_net_sockets(&net_dir.join("udp"));
    let udp6 = count_proc_net_sockets(&net_dir.join("udp6"));

    if tcp4.is_none() && tcp6.is_none() && udp4.is_none() && udp6.is_none() {
        return None;
    }
    let tcp_count = tcp4.unwrap_or(0).saturating_add(tcp6.unwrap_or(0));
    let udp_count = udp4.unwrap_or(0).saturating_add(udp6.unwrap_or(0));
    let denom = tcp_count.max(1) as f64;
    Some(round_places((udp_count as f64) / denom, 4))
}

fn parse_throttle_count(sys_root: &Path) -> Option<u64> {
    let cpu_dir = sys_root.join("devices").join("system").join("cpu");
    let entries = fs::read_dir(cpu_dir).ok()?;
    let mut found_any = false;
    let mut total: u64 = 0;

    for entry in entries.flatten() {
        let fname = entry.file_name();
        let Some(name_str) = fname.to_str() else {
            continue;
        };
        if let Some(suffix) = name_str.strip_prefix("cpu") {
            if !suffix.is_empty() && suffix.bytes().all(|b| b.is_ascii_digit()) {
                let throttle_path = entry
                    .path()
                    .join("thermal_throttle")
                    .join("core_throttle_count");
                if throttle_path.exists() {
                    found_any = true;
                    if let Ok(raw) = fs::read_to_string(&throttle_path) {
                        if let Ok(v) = raw.trim().parse::<u64>() {
                            total = total.saturating_add(v);
                        }
                    }
                }
            }
        }
    }

    if found_any {
        Some(total)
    } else {
        None
    }
}

fn parse_meminfo(proc_root: &Path) -> MemInfoParsed {
    let Ok(content) = fs::read_to_string(proc_root.join("meminfo")) else {
        return MemInfoParsed::default();
    };
    let mut total: Option<u64> = None;
    let mut free: Option<u64> = None;
    let mut avail: Option<u64> = None;
    let mut buffers: u64 = 0;
    let mut cached: u64 = 0;
    let mut sreclaimable: u64 = 0;
    let mut swap_total: Option<u64> = None;
    let mut swap_free: Option<u64> = None;

    for line in content.lines() {
        let mut it = line.split_whitespace();
        let (Some(k), Some(v_str)) = (it.next(), it.next()) else {
            continue;
        };
        let Ok(kb) = v_str.parse::<u64>() else {
            continue;
        };
        let bytes = kb.saturating_mul(1024);
        match k {
            "MemTotal:" => total = Some(bytes),
            "MemFree:" => free = Some(bytes),
            "MemAvailable:" => avail = Some(bytes),
            "Buffers:" => buffers = bytes,
            "Cached:" => cached = bytes,
            "SReclaimable:" => sreclaimable = bytes,
            "SwapTotal:" => swap_total = Some(bytes),
            "SwapFree:" => swap_free = Some(bytes),
            _ => {}
        }
    }

    let mut out = MemInfoParsed::default();
    if let Some(mem_total) = total {
        let mem_free = free.unwrap_or(0);
        let mem_cached = cached.saturating_add(sreclaimable);
        let mut mem_avail = match avail {
            Some(a) if a > 0 => a,
            _ => mem_free.saturating_add(buffers).saturating_add(mem_cached),
        };
        if mem_avail > mem_total {
            mem_avail = mem_free;
        }
        let mem_used = mem_total.saturating_sub(mem_avail);
        let mem_pct = if mem_total > 0 {
            round_places(((mem_used as f64) / (mem_total as f64)) * 100.0, 1)
        } else {
            0.0
        };
        out.total = Some(mem_total);
        out.available = Some(mem_avail);
        out.used = Some(mem_used);
        out.cached = Some(mem_cached);
        out.buffers = Some(buffers);
        out.percent = Some(mem_pct);
    }

    if let (Some(st), Some(sf)) = (swap_total, swap_free) {
        let su = st.saturating_sub(sf);
        let sp = if st > 0 {
            round_places(((su as f64) / (st as f64)) * 100.0, 1)
        } else {
            0.0
        };
        out.swap_percent = Some(sp);
    }

    out
}

fn parse_loadavg(proc_root: &Path) -> (Option<f64>, Option<f64>, Option<f64>) {
    let Ok(content) = fs::read_to_string(proc_root.join("loadavg")) else {
        return (None, None, None);
    };
    let mut it = content.split_whitespace();
    let l1 = it.next().and_then(|s| s.parse::<f64>().ok());
    let l5 = it.next().and_then(|s| s.parse::<f64>().ok());
    let l15 = it.next().and_then(|s| s.parse::<f64>().ok());
    (l1, l5, l15)
}

fn parse_net_dev(proc_root: &Path) -> NetDevParsed {
    let Ok(content) = fs::read_to_string(proc_root.join("net").join("dev")) else {
        return NetDevParsed::default();
    };
    let mut out = NetDevParsed::default();
    for line in content.lines().skip(2) {
        let Some(colon) = line.rfind(':') else {
            continue;
        };
        let fields: Vec<u64> = line[colon + 1..]
            .split_whitespace()
            .filter_map(|s| s.parse::<u64>().ok())
            .collect();
        if fields.len() >= 12 {
            out.bytes_recv = out.bytes_recv.saturating_add(fields[0]);
            out.packets_recv = out.packets_recv.saturating_add(fields[1]);
            let errin = fields[2];
            let dropin = fields[3];
            out.bytes_sent = out.bytes_sent.saturating_add(fields[8]);
            out.packets_sent = out.packets_sent.saturating_add(fields[9]);
            let errout = fields[10];
            let dropout = fields[11];
            out.errs = out.errs.saturating_add(errin.saturating_add(errout));
            out.drops = out.drops.saturating_add(dropin.saturating_add(dropout));
            out.present = true;
        }
    }
    out
}

fn parse_diskstats(proc_root: &Path, sys_root: &Path) -> DiskStatsParsed {
    let Ok(content) = fs::read_to_string(proc_root.join("diskstats")) else {
        return DiskStatsParsed::default();
    };
    let sys_block_dir = sys_root.join("block");
    let has_sys_block = sys_block_dir.is_dir();

    let mut out = DiskStatsParsed::default();
    for line in content.lines() {
        let fields: Vec<&str> = line.split_whitespace().collect();
        let flen = fields.len();
        let (name, reads, rsectors, rtime, writes, wsectors, wtime) = if flen == 14 || flen >= 18 {
            let name = fields[2];
            let Ok(reads) = fields[3].parse::<u64>() else { continue };
            let Ok(rsectors) = fields[5].parse::<u64>() else { continue };
            let Ok(rtime) = fields[6].parse::<u64>() else { continue };
            let Ok(writes) = fields[7].parse::<u64>() else { continue };
            let Ok(wsectors) = fields[9].parse::<u64>() else { continue };
            let Ok(wtime) = fields[10].parse::<u64>() else { continue };
            (name, reads, rsectors, rtime, writes, wsectors, wtime)
        } else if flen == 15 {
            let name = fields[3];
            let Ok(reads) = fields[2].parse::<u64>() else { continue };
            let Ok(rsectors) = fields[5].parse::<u64>() else { continue };
            let Ok(rtime) = fields[6].parse::<u64>() else { continue };
            let Ok(writes) = fields[7].parse::<u64>() else { continue };
            let Ok(wsectors) = fields[9].parse::<u64>() else { continue };
            let Ok(wtime) = fields[10].parse::<u64>() else { continue };
            (name, reads, rsectors, rtime, writes, wsectors, wtime)
        } else {
            continue;
        };

        if has_sys_block {
            let escaped = name.replace('/', "!");
            if !sys_block_dir.join(escaped).exists() {
                continue;
            }
        }

        out.read_count = out.read_count.saturating_add(reads);
        out.write_count = out.write_count.saturating_add(writes);
        out.read_bytes = out
            .read_bytes
            .saturating_add(rsectors.saturating_mul(DISK_SECTOR_SIZE));
        out.write_bytes = out
            .write_bytes
            .saturating_add(wsectors.saturating_mul(DISK_SECTOR_SIZE));
        out.read_time = out.read_time.saturating_add(rtime);
        out.write_time = out.write_time.saturating_add(wtime);
        out.present = true;
    }

    out
}

fn parse_cpu_freq_mhz(proc_root: &Path, sys_root: &Path) -> Option<f64> {
    let cpu_dir = sys_root.join("devices").join("system").join("cpu");
    if let Ok(entries) = fs::read_dir(&cpu_dir) {
        let mut sum_khz = 0.0;
        let mut count = 0usize;
        for entry in entries.flatten() {
            let fname = entry.file_name();
            let Some(name_str) = fname.to_str() else {
                continue;
            };
            if let Some(suffix) = name_str.strip_prefix("cpu") {
                if !suffix.is_empty() && suffix.bytes().all(|b| b.is_ascii_digit()) {
                    let cpufreq = entry.path().join("cpufreq");
                    let raw = fs::read_to_string(cpufreq.join("scaling_cur_freq"))
                        .or_else(|_| fs::read_to_string(cpufreq.join("cpuinfo_cur_freq")));
                    if let Ok(s) = raw {
                        if let Ok(khz) = s.trim().parse::<f64>() {
                            sum_khz += khz;
                            count += 1;
                        }
                    }
                }
            }
        }
        if count > 0 {
            return Some((sum_khz / (count as f64)) / 1000.0);
        }
    }

    // Fallback to /proc/cpuinfo "cpu MHz"
    let content = fs::read_to_string(proc_root.join("cpuinfo")).ok()?;
    let mut sum_mhz = 0.0;
    let mut count = 0usize;
    for line in content.lines() {
        if line.starts_with("cpu MHz") {
            if let Some((_, rhs)) = line.split_once(':') {
                if let Ok(mhz) = rhs.trim().parse::<f64>() {
                    sum_mhz += mhz;
                    count += 1;
                }
            }
        }
    }
    if count > 0 {
        Some(sum_mhz / (count as f64))
    } else {
        None
    }
}

// ---------------------------------------------------------------------------
// Delta helpers & core collection
// ---------------------------------------------------------------------------

#[inline]
fn counter_rate_u64(curr: Option<u64>, prev: Option<u64>, elapsed: Option<f64>) -> Option<f64> {
    let (Some(c), Some(p), Some(dt)) = (curr, prev, elapsed) else {
        return None;
    };
    if dt <= 0.0 {
        return None;
    }
    Some(((c as f64 - p as f64) / dt).max(0.0))
}

#[inline]
fn rate_mb_s_u64(curr: Option<u64>, prev: Option<u64>, elapsed: Option<f64>) -> Option<f64> {
    let (Some(c), Some(p), Some(dt)) = (curr, prev, elapsed) else {
        return None;
    };
    if dt <= 0.0 {
        return None;
    }
    Some((((c as f64 - p as f64) / dt) / (1024.0 * 1024.0)).max(0.0))
}

#[allow(clippy::too_many_arguments)]
fn collect_into_store(
    store: &SnapshotStore,
    proc_root: &Path,
    sys_root: &Path,
    invol_entries: Option<Vec<(i64, u64, u64)>>,
    now_mono_override: Option<f64>,
    prime_interval_sec: f64,
    cores_override: Option<usize>,
    clk_tck: f64,
    swap_page_bytes: u64,
) -> Arc<Layer1ProcSnapshot> {
    let mut guard = store.state.lock().unwrap_or_else(|e| e.into_inner());

    let mut now_mono = now_mono_override.unwrap_or_else(monotonic_now_sec);

    // 1. CPU /proc/stat with optional prime sleep (matching SystemCpuMonitor)
    let needs_prime = match &guard.last_cpu_stat {
        None => true,
        Some((prev_t, _)) => (now_mono - *prev_t) > CPU_STALE_THRESHOLD_SEC,
    };

    let (cpu_r0_opt, cpu_r1_opt, cpu_dt) = if needs_prime && prime_interval_sec > 0.0 && now_mono_override.is_none() {
        let r0 = parse_proc_stat(proc_root, clk_tck);
        let t0 = now_mono;
        if r0.is_some() {
            thread::sleep(Duration::from_secs_f64(prime_interval_sec));
            now_mono = monotonic_now_sec();
            let r1 = parse_proc_stat(proc_root, clk_tck);
            (r0, r1, now_mono - t0)
        } else {
            (None, None, 0.0)
        }
    } else {
        let prev = guard.last_cpu_stat.clone();
        let r1 = parse_proc_stat(proc_root, clk_tck);
        match prev {
            Some((t0, r0)) => (Some(r0), r1, now_mono - t0),
            None => (None, r1, 0.0),
        }
    };

    let elapsed = guard.last_time.and_then(|prev_t| {
        let dt = now_mono - prev_t;
        if dt > 0.0 {
            Some(dt)
        } else {
            None
        }
    });

    // Compute CPU usage % + per-core %
    let (
        cpu_usage_percent,
        cpu_user_percent,
        cpu_system_percent,
        cpu_idle_percent,
        per_core_percent,
        cpu_sample_valid,
        cpu_sample_interval,
    ) = match (&cpu_r0_opt, &cpu_r1_opt) {
        (Some(r0), Some(r1)) if (r1.host_total - r0.host_total) > 0.0 && cpu_dt > 0.0 => {
            let d_total = r1.host_total - r0.host_total;
            let d_busy = r1.host_busy - r0.host_busy;
            let d_user = r1.host_user - r0.host_user;
            let d_sys = r1.host_system - r0.host_system;

            let cpu_pct = round_places(((d_busy / d_total) * 100.0).clamp(0.0, 100.0), 2);
            let user_pct = round_places(((d_user / d_total) * 100.0).clamp(0.0, 100.0), 2);
            let sys_pct = round_places(((d_sys / d_total) * 100.0).clamp(0.0, 100.0), 2);
            let idle_pct = round_places((100.0 - cpu_pct).clamp(0.0, 100.0), 2);

            let n_cores = r0.cores.len().min(r1.cores.len());
            let mut per_core = Vec::with_capacity(n_cores);
            for i in 0..n_cores {
                let c_dtot = r1.cores[i].0 - r0.cores[i].0;
                let c_dbusy = r1.cores[i].1 - r0.cores[i].1;
                let cpct = if c_dtot > 0.0 {
                    round_places(((c_dbusy / c_dtot) * 100.0).clamp(0.0, 100.0), 1)
                } else {
                    0.0
                };
                per_core.push(cpct);
            }
            guard.last_cpu_sample = Some((cpu_pct, user_pct, sys_pct, idle_pct, per_core.clone()));
            (
                cpu_pct,
                user_pct,
                sys_pct,
                idle_pct,
                per_core,
                true,
                round_places(cpu_dt, 3),
            )
        }
        _ => {
            if let Some((c, u, s, i, ref pc)) = guard.last_cpu_sample {
                (c, u, s, i, pc.clone(), false, 0.0)
            } else {
                let n = cpu_r1_opt
                    .as_ref()
                    .map(|r| r.cores.len())
                    .or(cores_override)
                    .unwrap_or(1);
                (0.0, 0.0, 0.0, 100.0, vec![0.0; n], false, 0.0)
            }
        }
    };

    if let Some(ref r1) = cpu_r1_opt {
        guard.last_cpu_stat = Some((now_mono, r1.clone()));
    }

    // CPU iowait % (matching layer1_system.py lines 280-287)
    let cpu_iowait_time = cpu_r1_opt.as_ref().and_then(|r| r.iowait_sec);
    let cpu_total_sec = cpu_r1_opt.as_ref().map(|r| r.total_sec);
    let mut cpu_iowait_percent = None;
    if let (Some(curr_io), Some(prev_io), Some(curr_tot), Some(prev_tot)) = (
        cpu_iowait_time,
        guard.last_cpu_iowait,
        cpu_total_sec,
        guard.last_cpu_total,
    ) {
        let total_delta = curr_tot - prev_tot;
        if total_delta > 0.0 {
            cpu_iowait_percent = Some(((curr_io - prev_io) / total_delta * 100.0).max(0.0));
        }
    }
    guard.last_cpu_iowait = cpu_iowait_time;
    guard.last_cpu_total = cpu_total_sec;

    let cores = cores_override
        .or_else(|| cpu_r1_opt.as_ref().map(|r| r.cores.len()).filter(|&n| n > 0))
        .unwrap_or(1)
        .max(1);
    let nr_running_per_core = cpu_r1_opt
        .as_ref()
        .and_then(|r| r.procs_running)
        .map(|pr| (pr as f64) / (cores as f64));

    // Involuntary context switch rate (keyed by (pid, create_time_bits))
    let mut invol_map: HashMap<(i64, u64), u64> = HashMap::new();
    if let Some(entries) = invol_entries {
        invol_map.reserve(entries.len());
        for (pid, ct_bits, cnt) in entries {
            invol_map.insert((pid, ct_bits), cnt);
        }
    }
    let mut involuntary_context_switch_rate = None;
    if let (Some(ref prev_invol), Some(dt)) = (&guard.last_invol_by_pid, elapsed) {
        let mut delta: u64 = 0;
        for (k, &cnt) in &invol_map {
            if let Some(&prev_cnt) = prev_invol.get(k) {
                delta = delta.saturating_add(cnt.saturating_sub(prev_cnt));
            }
        }
        involuntary_context_switch_rate = Some((delta as f64) / dt);
    }
    guard.last_invol_by_pid = Some(invol_map);

    // 2. Parse remaining /proc and /sys files
    let mem = parse_meminfo(proc_root);
    let (allocstall, pgmajfault, swap_sin, swap_sout) = parse_vmstat(proc_root, swap_page_bytes);
    let (load_avg1, load_avg5, load_avg15) = parse_loadavg(proc_root);
    let (cpu_psi_some, _) = parse_psi(proc_root, "cpu");
    let (mem_psi_some, mem_psi_full) = parse_psi(proc_root, "memory");
    let (io_psi_some, io_psi_full) = parse_psi(proc_root, "io");
    let tcp_retrans = parse_tcp_retrans(proc_root);
    let system_open_fds = parse_system_open_fds(proc_root);
    let udp_tcp_ratio = parse_udp_tcp_ratio(proc_root);
    let throttle = parse_throttle_count(sys_root);
    let disk = parse_diskstats(proc_root, sys_root);
    let net = parse_net_dev(proc_root);
    let cpu_current_freq = parse_cpu_freq_mhz(proc_root, sys_root);

    // 3. Monotonic deltas
    let swap_out_rate = rate_mb_s_u64(swap_sout, guard.last_swap_sout, elapsed);
    guard.last_swap_sout = swap_sout;

    let mut disk_read = None;
    let mut disk_write = None;
    let mut disk_read_time = None;
    let mut disk_write_time = None;
    let mut io_latency = None;
    if disk.present {
        disk_read = rate_mb_s_u64(Some(disk.read_bytes), guard.last_disk_read_bytes, elapsed);
        disk_write = rate_mb_s_u64(Some(disk.write_bytes), guard.last_disk_write_bytes, elapsed);
        disk_read_time = Some(disk.read_time);
        disk_write_time = Some(disk.write_time);

        if let (Some(prev_rc), Some(prev_wc), Some(prev_rt), Some(prev_wt), Some(_dt)) = (
            guard.last_disk_read_count,
            guard.last_disk_write_count,
            guard.last_disk_read_time,
            guard.last_disk_write_time,
            elapsed,
        ) {
            let ops = disk
                .read_count
                .saturating_sub(prev_rc)
                .saturating_add(disk.write_count.saturating_sub(prev_wc));
            let busy_ms = disk
                .read_time
                .saturating_sub(prev_rt)
                .saturating_add(disk.write_time.saturating_sub(prev_wt));
            io_latency = Some(if ops > 0 {
                ((busy_ms as f64) / (ops as f64)).max(0.0)
            } else {
                0.0
            });
        }

        guard.last_disk_read_bytes = Some(disk.read_bytes);
        guard.last_disk_write_bytes = Some(disk.write_bytes);
        guard.last_disk_read_count = Some(disk.read_count);
        guard.last_disk_write_count = Some(disk.write_count);
        guard.last_disk_read_time = Some(disk.read_time);
        guard.last_disk_write_time = Some(disk.write_time);
    }

    let mut net_rate_mb_s = None;
    let mut net_in_mbps = None;
    let mut net_out_mbps = None;
    if net.present {
        if let (Some(prev_sent), Some(prev_recv), Some(dt)) = (
            guard.last_net_bytes_sent,
            guard.last_net_bytes_recv,
            elapsed,
        ) {
            let sent_delta = net.bytes_sent.saturating_sub(prev_sent) as f64;
            let recv_delta = net.bytes_recv.saturating_sub(prev_recv) as f64;
            let sent_mb_s = (sent_delta / dt) / (1024.0 * 1024.0);
            let recv_mb_s = (recv_delta / dt) / (1024.0 * 1024.0);
            net_rate_mb_s = Some(sent_mb_s + recv_mb_s);
            net_in_mbps = Some(round_places((recv_delta * 8.0) / (1_000_000.0 * dt), 2));
            net_out_mbps = Some(round_places((sent_delta * 8.0) / (1_000_000.0 * dt), 2));
        }
        guard.last_net_bytes_sent = Some(net.bytes_sent);
        guard.last_net_bytes_recv = Some(net.bytes_recv);
    }

    let direct_reclaim_rate = counter_rate_u64(allocstall, guard.last_allocstall, elapsed);
    let major_page_fault_rate = counter_rate_u64(pgmajfault, guard.last_pgmajfault, elapsed);
    guard.last_allocstall = allocstall;
    guard.last_pgmajfault = pgmajfault;

    let tcp_retrans_rate = counter_rate_u64(tcp_retrans, guard.last_tcp_retrans, elapsed);
    guard.last_tcp_retrans = tcp_retrans;

    let thermal_throttling_events = counter_rate_u64(throttle, guard.last_throttle, elapsed);
    guard.last_throttle = throttle;

    guard.last_time = Some(now_mono);
    drop(guard);

    let snap = Layer1ProcSnapshot {
        seq: 0,
        captured_mono: now_mono,
        cpu_usage_percent,
        cpu_sample_valid,
        cpu_sample_interval,
        cpu_user_percent,
        cpu_system_percent,
        cpu_idle_percent,
        per_core_percent,
        cpu_current_freq,
        cpu_user_time: cpu_r1_opt.as_ref().map(|r| r.user_sec),
        cpu_system_time: cpu_r1_opt.as_ref().map(|r| r.system_sec),
        cpu_idle_time: cpu_r1_opt.as_ref().map(|r| r.idle_sec),
        cpu_iowait_time,
        cpu_busy_time: cpu_r1_opt.as_ref().map(|r| r.busy_sec),
        cpu_ctx_switches: cpu_r1_opt.as_ref().and_then(|r| r.ctx_switches),
        cpu_iowait_percent,
        nr_running_per_core,
        memory_total: mem.total,
        memory_percent: mem.percent,
        memory_used: mem.used,
        memory_available: mem.available,
        memory_cached: mem.cached,
        memory_buffers: mem.buffers,
        swap_percent: mem.swap_percent,
        swap_sin,
        swap_sout,
        swap_out_rate,
        disk_read,
        disk_write,
        disk_read_time,
        disk_write_time,
        io_latency,
        net_rate_mb_s,
        net_in_mbps,
        net_out_mbps,
        net_bytes_sent: if net.present { Some(net.bytes_sent) } else { None },
        net_bytes_received: if net.present { Some(net.bytes_recv) } else { None },
        net_packets_sent: if net.present { Some(net.packets_sent) } else { None },
        net_packets_received: if net.present { Some(net.packets_recv) } else { None },
        net_errs: if net.present { Some(net.errs) } else { None },
        net_drops: if net.present { Some(net.drops) } else { None },
        load_avg1,
        load_avg5,
        load_avg15,
        cpu_psi_some_avg10: cpu_psi_some,
        memory_psi_some_avg10: mem_psi_some,
        memory_psi_full_avg10: mem_psi_full,
        io_psi_some_avg10: io_psi_some,
        io_psi_full_avg10: io_psi_full,
        involuntary_context_switch_rate,
        direct_reclaim_rate,
        major_page_fault_rate,
        system_open_fds,
        thermal_throttling_events,
        tcp_retrans_rate,
        udp_tcp_ratio,
    };

    store.publish(snap)
}

fn snapshot_to_pydict<'py>(py: Python<'py>, snap: &Layer1ProcSnapshot) -> PyResult<Py<PyDict>> {
    let d = PyDict::new(py);
    d.set_item("seq", snap.seq)?;
    d.set_item("captured_mono", snap.captured_mono)?;

    d.set_item("cpu_usage_percent", snap.cpu_usage_percent)?;
    d.set_item("cpu_sample_valid", snap.cpu_sample_valid)?;
    d.set_item("cpu_sample_interval", snap.cpu_sample_interval)?;
    d.set_item("user_percent", snap.cpu_user_percent)?;
    d.set_item("system_percent", snap.cpu_system_percent)?;
    d.set_item("idle_percent", snap.cpu_idle_percent)?;
    d.set_item("per_core_percent", PyList::new(py, &snap.per_core_percent)?)?;
    d.set_item("cpu_current_freq", snap.cpu_current_freq)?;
    d.set_item("cpu_user_time", snap.cpu_user_time)?;
    d.set_item("cpu_system_time", snap.cpu_system_time)?;
    d.set_item("cpu_idle_time", snap.cpu_idle_time)?;
    d.set_item("cpu_iowait_time", snap.cpu_iowait_time)?;
    d.set_item("cpu_busy_time", snap.cpu_busy_time)?;
    d.set_item("cpu_ctx_switches", snap.cpu_ctx_switches)?;
    d.set_item("cpu_iowait_percent", snap.cpu_iowait_percent)?;
    d.set_item("nr_running_per_core", snap.nr_running_per_core)?;

    d.set_item("memory_total", snap.memory_total)?;
    d.set_item("memory_percent", snap.memory_percent)?;
    d.set_item("memory_used", snap.memory_used)?;
    d.set_item("memory_available", snap.memory_available)?;
    d.set_item("memory_cached", snap.memory_cached)?;
    d.set_item("memory_buffers", snap.memory_buffers)?;
    d.set_item("swap_percent", snap.swap_percent)?;
    d.set_item("swap_sin", snap.swap_sin)?;
    d.set_item("swap_sout", snap.swap_sout)?;
    d.set_item("swap_out_rate", snap.swap_out_rate)?;

    d.set_item("disk_read", snap.disk_read)?;
    d.set_item("disk_write", snap.disk_write)?;
    d.set_item("disk_read_time", snap.disk_read_time)?;
    d.set_item("disk_write_time", snap.disk_write_time)?;
    d.set_item("io_latency", snap.io_latency)?;

    d.set_item("net_rate_mb_s", snap.net_rate_mb_s)?;
    d.set_item("net_in_mbps", snap.net_in_mbps)?;
    d.set_item("net_out_mbps", snap.net_out_mbps)?;
    d.set_item("net_bytes_sent", snap.net_bytes_sent)?;
    d.set_item("net_bytes_received", snap.net_bytes_received)?;
    d.set_item("net_packets_sent", snap.net_packets_sent)?;
    d.set_item("net_packets_received", snap.net_packets_received)?;
    d.set_item("net_errs", snap.net_errs)?;
    d.set_item("net_drops", snap.net_drops)?;

    d.set_item("load_avg1", snap.load_avg1)?;
    d.set_item("load_avg5", snap.load_avg5)?;
    d.set_item("load_avg15", snap.load_avg15)?;

    d.set_item("cpu_psi_some_avg10", snap.cpu_psi_some_avg10)?;
    d.set_item("memory_psi_some_avg10", snap.memory_psi_some_avg10)?;
    d.set_item("memory_psi_full_avg10", snap.memory_psi_full_avg10)?;
    d.set_item("io_psi_some_avg10", snap.io_psi_some_avg10)?;
    d.set_item("io_psi_full_avg10", snap.io_psi_full_avg10)?;

    d.set_item("involuntary_context_switch_rate", snap.involuntary_context_switch_rate)?;
    d.set_item("direct_reclaim_rate", snap.direct_reclaim_rate)?;
    d.set_item("major_page_fault_rate", snap.major_page_fault_rate)?;
    d.set_item("system_open_fds", snap.system_open_fds)?;
    d.set_item("thermal_throttling_events", snap.thermal_throttling_events)?;
    d.set_item("tcp_retrans_rate", snap.tcp_retrans_rate)?;
    d.set_item("udp_tcp_ratio", snap.udp_tcp_ratio)?;
    Ok(d.unbind())
}

fn convert_invol_entries(invol_by_pid: Option<Vec<(i64, f64, u64)>>) -> Option<Vec<(i64, u64, u64)>> {
    invol_by_pid.map(|v| {
        v.into_iter()
            .map(|(pid, ct, cnt)| (pid, ct.to_bits(), cnt))
            .collect()
    })
}

// ---------------------------------------------------------------------------
// PyO3 Exports
// ---------------------------------------------------------------------------

#[pyfunction]
#[pyo3(signature = (
    proc_root="/proc",
    sys_root="/sys",
    invol_by_pid=None,
    now_mono=None,
    prime_interval_sec=0.05,
    cores=None,
    clk_tck=100.0,
    swap_page_bytes=4096
))]
#[allow(clippy::too_many_arguments)]
pub fn sample_linux_layer1_rs(
    py: Python<'_>,
    proc_root: &str,
    sys_root: &str,
    invol_by_pid: Option<Vec<(i64, f64, u64)>>,
    now_mono: Option<f64>,
    prime_interval_sec: f64,
    cores: Option<usize>,
    clk_tck: f64,
    swap_page_bytes: u64,
) -> PyResult<Py<PyDict>> {
    let p_root = PathBuf::from(proc_root);
    let s_root = PathBuf::from(sys_root);
    let invol_bits = convert_invol_entries(invol_by_pid);
    let snap = py.allow_threads(|| {
        collect_into_store(
            &GLOBAL_STORE,
            &p_root,
            &s_root,
            invol_bits,
            now_mono,
            prime_interval_sec,
            cores,
            clk_tck,
            swap_page_bytes,
        )
    });
    snapshot_to_pydict(py, &snap)
}

#[pyfunction]
#[pyo3(signature = (max_age_sec=Some(5.0), now_mono=None))]
pub fn get_cached_linux_layer1_rs(
    py: Python<'_>,
    max_age_sec: Option<f64>,
    now_mono: Option<f64>,
) -> PyResult<Option<Py<PyDict>>> {
    let now = now_mono.unwrap_or_else(monotonic_now_sec);
    let cached = py.allow_threads(|| GLOBAL_STORE.get_cached(max_age_sec, now));
    match cached {
        Some(snap) => Ok(Some(snapshot_to_pydict(py, &snap)?)),
        None => Ok(None),
    }
}

#[pyfunction]
pub fn reset_linux_layer1_state_rs(py: Python<'_>) {
    py.allow_threads(|| GLOBAL_STORE.reset());
}

#[pyclass]
pub struct RustLayer1Collector {
    proc_root: PathBuf,
    sys_root: PathBuf,
    clk_tck: f64,
    cores: Option<usize>,
    swap_page_bytes: u64,
    store: SnapshotStore,
}

#[pymethods]
impl RustLayer1Collector {
    #[new]
    #[pyo3(signature = (proc_root="/proc", sys_root="/sys", clk_tck=100.0, cores=None, swap_page_bytes=4096))]
    fn new(
        proc_root: &str,
        sys_root: &str,
        clk_tck: f64,
        cores: Option<usize>,
        swap_page_bytes: u64,
    ) -> Self {
        Self {
            proc_root: PathBuf::from(proc_root),
            sys_root: PathBuf::from(sys_root),
            clk_tck,
            cores,
            swap_page_bytes,
            store: SnapshotStore::new(),
        }
    }

    #[pyo3(signature = (invol_by_pid=None, now_mono=None, prime_interval_sec=0.0))]
    fn sample(
        &self,
        py: Python<'_>,
        invol_by_pid: Option<Vec<(i64, f64, u64)>>,
        now_mono: Option<f64>,
        prime_interval_sec: f64,
    ) -> PyResult<Py<PyDict>> {
        let invol_bits = convert_invol_entries(invol_by_pid);
        let snap = py.allow_threads(|| {
            collect_into_store(
                &self.store,
                &self.proc_root,
                &self.sys_root,
                invol_bits,
                now_mono,
                prime_interval_sec,
                self.cores,
                self.clk_tck,
                self.swap_page_bytes,
            )
        });
        snapshot_to_pydict(py, &snap)
    }

    #[pyo3(signature = (max_age_sec=Some(5.0), now_mono=None))]
    fn get_cached(
        &self,
        py: Python<'_>,
        max_age_sec: Option<f64>,
        now_mono: Option<f64>,
    ) -> PyResult<Option<Py<PyDict>>> {
        let now = now_mono.unwrap_or_else(monotonic_now_sec);
        let cached = py.allow_threads(|| self.store.get_cached(max_age_sec, now));
        match cached {
            Some(snap) => Ok(Some(snapshot_to_pydict(py, &snap)?)),
            None => Ok(None),
        }
    }

    fn reset(&self, py: Python<'_>) {
        py.allow_threads(|| self.store.reset());
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::{SystemTime, UNIX_EPOCH};

    fn make_temp_dir(label: &str) -> PathBuf {
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let dir = std::env::temp_dir().join(format!("focusos_l1_{}_{}", label, nanos));
        fs::create_dir_all(&dir).unwrap();
        dir
    }

    fn write_fixture_tick(
        proc_root: &Path,
        sys_root: &Path,
        tick: u64,
    ) {
        fs::create_dir_all(proc_root.join("pressure")).unwrap();
        fs::create_dir_all(proc_root.join("net")).unwrap();
        fs::create_dir_all(proc_root.join("sys").join("fs")).unwrap();
        fs::create_dir_all(
            sys_root
                .join("devices")
                .join("system")
                .join("cpu")
                .join("cpu0")
                .join("thermal_throttle"),
        )
        .unwrap();
        fs::create_dir_all(sys_root.join("block").join("sda")).unwrap();

        let user = 1000 + tick * 60;
        let system = 500 + tick * 20;
        let idle = 8000 + tick * 100;
        let iowait = 100 + tick * 20;
        let ctxt = 50000 + tick * 4000;
        fs::write(
            proc_root.join("stat"),
            format!(
                "cpu  {} 0 {} {} {} 0 0 0 0 0\ncpu0 {} 0 {} {} {} 0 0 0 0 0\nctxt {}\nprocs_running 4\n",
                user, system, idle, iowait, user, system, idle, iowait, ctxt
            ),
        )
        .unwrap();

        fs::write(
            proc_root.join("pressure").join("cpu"),
            "some avg10=1.25 avg60=0.50 avg300=0.25 total=1000\n",
        )
        .unwrap();
        fs::write(
            proc_root.join("pressure").join("memory"),
            "some avg10=2.50 avg60=1.00 avg300=0.50 total=2000\nfull avg10=0.75 avg60=0.20 avg300=0.10 total=500\n",
        )
        .unwrap();
        fs::write(
            proc_root.join("pressure").join("io"),
            "some avg10=3.10 avg60=1.10 avg300=0.40 total=3000\nfull avg10=0.45 avg60=0.15 avg300=0.05 total=400\n",
        )
        .unwrap();

        fs::write(
            proc_root.join("vmstat"),
            format!(
                "allocstall_normal {}\nallocstall_movable {}\npgmajfault {}\npswpin {}\npswpout {}\n",
                10 + tick * 5,
                20 + tick * 3,
                100 + tick * 12,
                100 + tick * 2,
                50 + tick * 256
            ),
        )
        .unwrap();

        fs::write(
            proc_root.join("net").join("snmp"),
            format!(
                "Tcp: RtoAlgorithm ActiveOpens RetransSegs OutRsts\nTcp: 1 50 {} 2\n",
                40 + tick * 7
            ),
        )
        .unwrap();

        fs::write(
            proc_root.join("sys").join("fs").join("file-nr"),
            format!("{} 0 100000\n", 1200 + tick * 50),
        )
        .unwrap();

        let hdr = "  sl  local_address rem_address st\n";
        let row = "   0: 0100007F:1F90 00000000:0000 0A\n";
        fs::write(proc_root.join("net").join("tcp"), format!("{}{}", hdr, row.repeat(4))).unwrap();
        fs::write(proc_root.join("net").join("udp"), format!("{}{}", hdr, row.repeat(2))).unwrap();

        fs::write(
            sys_root
                .join("devices")
                .join("system")
                .join("cpu")
                .join("cpu0")
                .join("thermal_throttle")
                .join("core_throttle_count"),
            format!("{}\n", 5 + tick * 2),
        )
        .unwrap();

        fs::write(
            proc_root.join("meminfo"),
            "MemTotal:       16384000 kB\nMemFree:         4096000 kB\nMemAvailable:    8192000 kB\nBuffers:          512000 kB\nCached:          2048000 kB\nSReclaimable:     512000 kB\nSwapTotal:       4096000 kB\nSwapFree:        3072000 kB\n",
        )
        .unwrap();

        fs::write(proc_root.join("loadavg"), "1.25 0.90 0.75 2/300 1234\n").unwrap();

        let rsec = 10000 + tick * 2048; // +1 MB per tick
        let wsec = 20000 + tick * 4096; // +2 MB per tick
        let rcnt = 100 + tick * 10;
        let wcnt = 200 + tick * 10;
        let rtime = 500 + tick * 40;
        let wtime = 800 + tick * 60;
        fs::write(
            proc_root.join("diskstats"),
            format!(
                "   8       0 sda {} 0 {} {} {} 0 {} {} 0 0 0\n   8       1 sda1 {} 0 {} {} {} 0 {} {} 0 0 0\n",
                rcnt, rsec, rtime, wcnt, wsec, wtime,
                rcnt, rsec, rtime, wcnt, wsec, wtime
            ),
        )
        .unwrap();

        let recv_b = 1_000_000 + tick * 1_048_576;
        let sent_b = 500_000 + tick * 524_288;
        fs::write(
            proc_root.join("net").join("dev"),
            format!(
                "Inter-|   Receive |  Transmit\n face |bytes packets errs drop fifo frame compressed multicast|bytes packets errs drop fifo colls carrier compressed\n  eth0: {} 100 1 2 0 0 0 0 {} 80 3 4 0 0 0 0\n",
                recv_b, sent_b
            ),
        )
        .unwrap();
    }

    #[test]
    fn test_proc_sys_parsing_monotonic_deltas_and_atomic_cache() {
        let base = make_temp_dir("deltas");
        let proc_root = base.join("proc");
        let sys_root = base.join("sys");
        let store = SnapshotStore::new();

        write_fixture_tick(&proc_root, &sys_root, 0);
        let s0 = collect_into_store(
            &store,
            &proc_root,
            &sys_root,
            Some(vec![(101, 1000.0_f64.to_bits(), 50)]),
            Some(10.0),
            0.0,
            Some(2),
            100.0,
            SWAP_PAGE_BYTES,
        );
        assert_eq!(s0.seq, 1);
        assert!(s0.direct_reclaim_rate.is_none());
        assert_eq!(s0.nr_running_per_core, Some(2.0));
        assert_eq!(s0.cpu_psi_some_avg10, Some(1.25));
        assert_eq!(s0.memory_psi_some_avg10, Some(2.50));
        assert_eq!(s0.memory_psi_full_avg10, Some(0.75));
        assert_eq!(s0.udp_tcp_ratio, Some(0.5));
        assert_eq!(s0.memory_percent, Some(50.0));
        assert_eq!(s0.swap_percent, Some(25.0));

        write_fixture_tick(&proc_root, &sys_root, 1);
        let s1 = collect_into_store(
            &store,
            &proc_root,
            &sys_root,
            Some(vec![(101, 1000.0_f64.to_bits(), 80)]),
            Some(12.0),
            0.0,
            Some(2),
            100.0,
            SWAP_PAGE_BYTES,
        );
        assert_eq!(s1.seq, 2);
        // dt = 2.0s; d_busy = 80, d_total = 200 -> 40.0%
        assert!((s1.cpu_usage_percent - 40.0).abs() < 1e-6);
        assert!((s1.cpu_iowait_percent.unwrap() - 10.0).abs() < 1e-6);
        // allocstall delta = 8 over 2s = 4.0
        assert!((s1.direct_reclaim_rate.unwrap() - 4.0).abs() < 1e-6);
        // pgmajfault delta = 12 over 2s = 6.0
        assert!((s1.major_page_fault_rate.unwrap() - 6.0).abs() < 1e-6);
        // tcp_retrans delta = 7 over 2s = 3.5
        assert!((s1.tcp_retrans_rate.unwrap() - 3.5).abs() < 1e-6);
        // throttle delta = 2 over 2s = 1.0
        assert!((s1.thermal_throttling_events.unwrap() - 1.0).abs() < 1e-6);
        // invol ctx delta = 30 over 2s = 15.0
        assert!((s1.involuntary_context_switch_rate.unwrap() - 15.0).abs() < 1e-6);
        // swap_sout delta = 256 * 4096 = 1 MB over 2s = 0.5 MB/s
        assert!((s1.swap_out_rate.unwrap() - 0.5).abs() < 1e-6);
        // disk: +1 MB read, +2 MB write over 2s -> 0.5, 1.0 MB/s; ops=20, busy=100ms -> 5.0 ms/op
        assert!((s1.disk_read.unwrap() - 0.5).abs() < 1e-6);
        assert!((s1.disk_write.unwrap() - 1.0).abs() < 1e-6);
        assert!((s1.io_latency.unwrap() - 5.0).abs() < 1e-6);
        // net: +1.5 MB over 2s -> 0.75 MB/s
        assert!((s1.net_rate_mb_s.unwrap() - 0.75).abs() < 1e-6);

        // Atomic cached snapshot read
        let cached = store.get_cached(Some(5.0), 14.0).unwrap();
        assert_eq!(cached.seq, 2);
        assert!(store.get_cached(Some(1.0), 14.0).is_none());

        let _ = fs::remove_dir_all(&base);
    }
}
