use std::collections::{HashMap, HashSet};
#[cfg(target_os = "linux")]
use std::ffi::CStr;
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::RwLock;
#[cfg(target_os = "linux")]
use std::sync::{Arc, Condvar, Mutex};

use once_cell::sync::Lazy;
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyList, PyString};

use crate::proc_scanner::{
    parse_pid_stat_str, parse_u64_ascii, read_boot_time_sec, read_proc_into, resolve_proc_name_buf,
    ProcStatFields,
};
use crate::{is_protected_internal, match_bucket_internal};

static LIVE_PROC_BOOT_TIME: Lazy<f64> = Lazy::new(|| read_boot_time_sec(Path::new("/proc")));

#[derive(Clone)]
struct CachedProcMeta {
    raw_comm: String,
    resolved_name: String,
    is_protected: bool,
    matched_bucket: Option<&'static str>,
}

static LIVE_PROC_META_CACHE: Lazy<RwLock<HashMap<(i32, u64), CachedProcMeta>>> =
    Lazy::new(|| RwLock::new(HashMap::with_capacity(512)));

#[inline]
fn get_boot_time_sec(proc_root: &Path) -> f64 {
    if proc_root == Path::new("/proc") {
        *LIVE_PROC_BOOT_TIME
    } else {
        read_boot_time_sec(proc_root)
    }
}

#[inline]
fn format_pid_stack(pid: i32, buf: &mut [u8; 16]) -> &str {
    let mut n = pid.max(0) as u32;
    let mut i = buf.len();
    if n == 0 {
        i -= 1;
        buf[i] = b'0';
    } else {
        while n > 0 {
            i -= 1;
            buf[i] = b'0' + (n % 10) as u8;
            n /= 10;
        }
    }
    // SAFETY: digits are valid ASCII UTF-8
    unsafe { std::str::from_utf8_unchecked(&buf[i..]) }
}

#[cfg(target_os = "linux")]
const IOPRIO_WHO_PROCESS: libc::c_int = 1;
#[cfg(target_os = "linux")]
const IOPRIO_CLASS_SHIFT: u32 = 13;
#[cfg(target_os = "linux")]
const IOPRIO_PRIO_MASK: i32 = (1 << IOPRIO_CLASS_SHIFT) - 1;
#[cfg(target_os = "linux")]
const IOPRIO_CLASS_NONE: i32 = 0;
#[cfg(target_os = "linux")]
const IOPRIO_CLASS_BE: i32 = 2;
#[cfg(target_os = "linux")]
const IOPRIO_CLASS_IDLE: i32 = 3;

#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct DiscoveredCandidate {
    pub(crate) pid: i32,
    pub(crate) name: String,
    pub(crate) starttime_ticks: u64,
    pub(crate) nice: i64,
}

#[derive(Clone, Debug)]
struct SavedOriginalEntry {
    pid: i32,
    name: String,
    create_time: f64,
    starttime_ticks: u64,
    original_nice: i32,
    original_affinity: Vec<usize>,
    original_ionice: Option<(i32, i32)>,
}

#[derive(Clone, Debug)]
struct ActionRecord {
    pid: i32,
    process_name: String,
    workload: String,
    action: String,
    old_value: String,
    new_value: String,
    reason: String,
    success: bool,
    applied: bool,
    verified: bool,
    status: &'static str,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum ActuationMode {
    KernelVerified,
    AdvisoryOnly,
    DryRun,
}

impl ActuationMode {
    fn from_request(has_cap_sys_nice: bool, dry_run: bool) -> Self {
        if dry_run {
            Self::DryRun
        } else if has_cap_sys_nice {
            Self::KernelVerified
        } else {
            Self::AdvisoryOnly
        }
    }
}

#[derive(Debug)]
struct MutationOutcome {
    applied: bool,
    verified: bool,
    status: &'static str,
    reason: String,
}

#[derive(Clone, Debug)]
struct RestoreRequest {
    pid: i32,
    expected_create_time: f64,
    expected_starttime_ticks: Option<u64>,
    original_nice: i32,
    original_affinity: Vec<usize>,
    original_ionice: Option<(i32, i32)>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum SyscallErr {
    AccessDenied,
    NoSuchProcess,
    Unsupported,
    Other(i32),
}

impl SyscallErr {
    fn as_reason(self) -> &'static str {
        match self {
            SyscallErr::AccessDenied => "AccessDenied",
            SyscallErr::NoSuchProcess => "NoSuchProcess",
            SyscallErr::Unsupported => "Unsupported",
            SyscallErr::Other(_) => "OSError",
        }
    }
}

#[cfg(target_os = "linux")]
fn errno_to_syscall_err(err: i32) -> SyscallErr {
    match err {
        libc::EACCES | libc::EPERM => SyscallErr::AccessDenied,
        libc::ESRCH => SyscallErr::NoSuchProcess,
        libc::ENOSYS | libc::EINVAL => SyscallErr::Unsupported,
        other => SyscallErr::Other(other),
    }
}

#[cfg(target_os = "linux")]
fn set_nice_os(pid: i32, nice: i32) -> Result<(), SyscallErr> {
    let rc =
        unsafe { libc::setpriority(libc::PRIO_PROCESS, pid as libc::id_t, nice as libc::c_int) };
    if rc == 0 {
        Ok(())
    } else {
        let code = std::io::Error::last_os_error()
            .raw_os_error()
            .unwrap_or(libc::EPERM);
        Err(errno_to_syscall_err(code))
    }
}

#[cfg(not(target_os = "linux"))]
fn set_nice_os(_pid: i32, _nice: i32) -> Result<(), SyscallErr> {
    Err(SyscallErr::Unsupported)
}

#[cfg(target_os = "linux")]
fn get_cpu_affinity_os(pid: i32) -> Vec<usize> {
    let mut set: libc::cpu_set_t = unsafe { std::mem::zeroed() };
    let rc = unsafe {
        libc::sched_getaffinity(
            pid as libc::pid_t,
            std::mem::size_of::<libc::cpu_set_t>(),
            &mut set,
        )
    };
    if rc != 0 {
        return Vec::new();
    }
    let max_cpus = std::mem::size_of::<libc::cpu_set_t>() * 8;
    let mut cores = Vec::new();
    for cpu in 0..max_cpus {
        if unsafe { libc::CPU_ISSET(cpu, &set) } {
            cores.push(cpu);
        }
    }
    cores
}

#[cfg(not(target_os = "linux"))]
fn get_cpu_affinity_os(_pid: i32) -> Vec<usize> {
    Vec::new()
}

#[cfg(target_os = "linux")]
fn set_cpu_affinity_os(pid: i32, cores: &[usize]) -> Result<(), SyscallErr> {
    let mut set: libc::cpu_set_t = unsafe { std::mem::zeroed() };
    unsafe { libc::CPU_ZERO(&mut set) };
    let max_cpus = std::mem::size_of::<libc::cpu_set_t>() * 8;
    let mut any = false;
    for &cpu in cores {
        if cpu < max_cpus {
            unsafe { libc::CPU_SET(cpu, &mut set) };
            any = true;
        }
    }
    if !any {
        return Err(SyscallErr::Unsupported);
    }
    let rc = unsafe {
        libc::sched_setaffinity(
            pid as libc::pid_t,
            std::mem::size_of::<libc::cpu_set_t>(),
            &set,
        )
    };
    if rc == 0 {
        Ok(())
    } else {
        let code = std::io::Error::last_os_error()
            .raw_os_error()
            .unwrap_or(libc::EPERM);
        Err(errno_to_syscall_err(code))
    }
}

#[cfg(not(target_os = "linux"))]
fn set_cpu_affinity_os(_pid: i32, _cores: &[usize]) -> Result<(), SyscallErr> {
    Err(SyscallErr::Unsupported)
}

#[cfg(target_os = "linux")]
fn get_ioprio_os(pid: i32) -> Option<(i32, i32)> {
    let prio = unsafe {
        libc::syscall(
            libc::SYS_ioprio_get,
            IOPRIO_WHO_PROCESS as libc::c_long,
            pid as libc::c_long,
        )
    };
    if prio < 0 {
        return None;
    }
    let prio_i32 = prio as i32;
    let ioclass = prio_i32 >> IOPRIO_CLASS_SHIFT;
    let ioval = prio_i32 & IOPRIO_PRIO_MASK;
    Some((ioclass, ioval))
}

#[cfg(not(target_os = "linux"))]
fn get_ioprio_os(_pid: i32) -> Option<(i32, i32)> {
    None
}

#[cfg(target_os = "linux")]
fn set_ioprio_os(pid: i32, ioclass: i32, ioval: i32) -> Result<(), SyscallErr> {
    let normalized_val = if ioclass == IOPRIO_CLASS_NONE || ioclass == IOPRIO_CLASS_IDLE {
        0
    } else {
        ioval & IOPRIO_PRIO_MASK
    };
    let encoded = (ioclass << IOPRIO_CLASS_SHIFT) | normalized_val;
    let rc = unsafe {
        libc::syscall(
            libc::SYS_ioprio_set,
            IOPRIO_WHO_PROCESS as libc::c_long,
            pid as libc::c_long,
            encoded as libc::c_long,
        )
    };
    if rc == 0 {
        Ok(())
    } else {
        let code = std::io::Error::last_os_error()
            .raw_os_error()
            .unwrap_or(libc::EPERM);
        Err(errno_to_syscall_err(code))
    }
}

#[cfg(not(target_os = "linux"))]
fn set_ioprio_os(_pid: i32, _ioclass: i32, _ioval: i32) -> Result<(), SyscallErr> {
    Err(SyscallErr::Unsupported)
}

#[allow(clippy::too_many_arguments)]
fn mutate_and_verify(
    proc_root: &Path,
    pid: i32,
    old_nice: i32,
    target_nice: i32,
    affinity_cores: Option<&[usize]>,
    ioprio: Option<(i32, i32)>,
    mode: ActuationMode,
) -> MutationOutcome {
    match mode {
        ActuationMode::AdvisoryOnly => {
            return MutationOutcome {
                applied: false,
                verified: false,
                status: "advisory_only",
                reason: "CAP_SYS_NICE unavailable; kernel actuation disabled".to_string(),
            };
        }
        ActuationMode::DryRun => {
            return MutationOutcome {
                applied: false,
                verified: false,
                status: "dry_run",
                reason: "Dry run; no kernel state changed".to_string(),
            };
        }
        ActuationMode::KernelVerified => {}
    }

    let nice_needed = old_nice != target_nice;
    let affinity_needed = affinity_cores
        .map(|cores| get_cpu_affinity_os(pid) != cores)
        .unwrap_or(false);
    let ioprio_needed = ioprio
        .map(|desired| get_ioprio_os(pid) != Some(desired))
        .unwrap_or(false);
    if !nice_needed && !affinity_needed && !ioprio_needed {
        return MutationOutcome {
            applied: false,
            verified: true,
            status: "no_op",
            reason: "Kernel state already matches requested policy".to_string(),
        };
    }

    let mut applied = false;
    let mut failures = Vec::new();

    if nice_needed {
        match set_nice_os(pid, target_nice) {
            Ok(()) => applied = true,
            Err(err) => failures.push(format!("nice:{}", err.as_reason())),
        }
    }
    if affinity_needed {
        if let Some(cores) = affinity_cores {
            match set_cpu_affinity_os(pid, cores) {
                Ok(()) => applied = true,
                Err(err) => failures.push(format!("affinity:{}", err.as_reason())),
            }
        }
    }
    if ioprio_needed {
        if let Some((ioclass, ioval)) = ioprio {
            match set_ioprio_os(pid, ioclass, ioval) {
                Ok(()) => applied = true,
                Err(err) => failures.push(format!("ionice:{}", err.as_reason())),
            }
        }
    }

    let nice_verified = if nice_needed {
        let mut scratch = Vec::with_capacity(512);
        let mut path_buf = proc_root.to_path_buf();
        read_pid_stat_reused(&mut path_buf, pid, &mut scratch)
            .map(|stat| stat.nice == target_nice as i64)
            .unwrap_or(false)
    } else {
        true
    };
    let affinity_verified = affinity_cores
        .map(|cores| get_cpu_affinity_os(pid) == cores)
        .unwrap_or(true);
    let ioprio_verified = ioprio
        .map(|desired| get_ioprio_os(pid) == Some(desired))
        .unwrap_or(true);
    let verified = nice_verified && affinity_verified && ioprio_verified;

    if !nice_verified {
        failures.push("nice:readback_mismatch".to_string());
    }
    if !affinity_verified {
        failures.push("affinity:readback_mismatch".to_string());
    }
    if !ioprio_verified {
        failures.push("ionice:readback_mismatch".to_string());
    }

    let status = if verified {
        "verified"
    } else if applied {
        "partial"
    } else {
        "failed"
    };
    MutationOutcome {
        applied,
        verified,
        status,
        reason: if failures.is_empty() {
            "Kernel changes verified by readback".to_string()
        } else {
            failures.join(", ")
        },
    }
}

/// Parses real UID from `/proc/<pid>/status` bytes (`Uid:\t<real>\t<eff>\t<saved>\t<fs>`).
fn parse_real_uid_from_status(content: &[u8]) -> Option<u32> {
    for line in content.split(|&b| b == b'\n') {
        if let Some(rest) = line.strip_prefix(b"Uid:") {
            return parse_u64_ascii(rest).map(|v| v as u32);
        }
    }
    None
}

/// Reads `/proc/<pid>/stat` into a reusable buffer and reusable PathBuf without heap allocations.
fn read_pid_stat_reused(
    path_buf: &mut PathBuf,
    pid: i32,
    scratch: &mut Vec<u8>,
) -> Option<ProcStatFields> {
    let mut pid_buf = [0u8; 16];
    let pid_str = format_pid_stack(pid, &mut pid_buf);
    path_buf.push(pid_str);
    path_buf.push("stat");
    let res = read_proc_into(path_buf, scratch).and_then(|bytes| {
        let s = std::str::from_utf8(bytes).ok()?;
        parse_pid_stat_str(s)
    });
    path_buf.pop();
    path_buf.pop();
    res
}

#[cfg(all(test, target_os = "linux"))]
fn read_pid_stat(proc_root: &Path, pid: i32, scratch: &mut Vec<u8>) -> Option<ProcStatFields> {
    let mut path_buf = proc_root.to_path_buf();
    read_pid_stat_reused(&mut path_buf, pid, scratch)
}

#[cfg(target_os = "linux")]
#[inline]
fn build_rel_proc_cpath<'a>(pid: i32, suffix: Option<&[u8]>, out: &'a mut [u8; 48]) -> &'a CStr {
    let mut dig = [0u8; 16];
    let pid_bytes = format_pid_stack(pid, &mut dig).as_bytes();
    out[..pid_bytes.len()].copy_from_slice(pid_bytes);
    let mut pos = pid_bytes.len();
    if let Some(suf) = suffix {
        out[pos] = b'/';
        pos += 1;
        let copy_len = suf.len().min(out.len() - pos - 1);
        out[pos..pos + copy_len].copy_from_slice(&suf[..copy_len]);
        pos += copy_len;
    }
    out[pos] = 0;
    // SAFETY: valid ASCII bytes ending in single NUL terminator
    unsafe { CStr::from_bytes_with_nul_unchecked(&out[..=pos]) }
}

#[cfg(target_os = "linux")]
#[inline]
fn read_proc_at_stack<'a>(
    proc_fd: libc::c_int,
    rel_cstr: &CStr,
    buf: &'a mut [u8; 2048],
) -> Option<&'a [u8]> {
    let fd = unsafe { libc::openat(proc_fd, rel_cstr.as_ptr(), libc::O_RDONLY | libc::O_CLOEXEC) };
    if fd < 0 {
        return None;
    }
    let mut total = 0usize;
    while total < buf.len() {
        let n = unsafe {
            libc::read(
                fd,
                buf.as_mut_ptr().add(total) as *mut libc::c_void,
                buf.len() - total,
            )
        };
        if n > 0 {
            total += n as usize;
            // /proc/<pid>/stat and small /proc/<pid>/cmdline fit comfortably in 2048 bytes in 1 read
            if total < buf.len() {
                break;
            }
        } else if n == 0 {
            break;
        } else {
            let err = std::io::Error::last_os_error().raw_os_error().unwrap_or(0);
            if err == libc::EINTR {
                continue;
            }
            unsafe { libc::close(fd) };
            return None;
        }
    }
    unsafe { libc::close(fd) };
    Some(&buf[..total])
}

#[cfg(target_os = "linux")]
struct BorrowedStat<'a> {
    comm: &'a str,
    state_char: char,
    ppid: i64,
    nice: i64,
    starttime_ticks: u64,
    rss_pages: i64,
}

#[cfg(target_os = "linux")]
#[inline]
fn parse_pid_stat_borrowed(s: &str) -> Option<BorrowedStat<'_>> {
    let lparen = s.find('(')?;
    let rparen = s.rfind(") ")?;
    if rparen <= lparen {
        return None;
    }
    let comm = &s[lparen + 1..rparen];
    let after = &s[rparen + 2..];
    let mut it = after.split_ascii_whitespace();
    let state_char = it.next()?.chars().next().unwrap_or('S');
    let ppid = it.next()?.parse::<i64>().unwrap_or(0);
    // Advance past fields 5..=18 (14 tokens) to reach nice (field 19)
    for _ in 0..14 {
        it.next()?;
    }
    let nice = it.next()?.parse::<i64>().unwrap_or(0);
    // Advance past fields 20, 21 to reach starttime (field 22)
    it.next()?;
    it.next()?;
    let starttime_ticks = it.next()?.parse::<u64>().ok()?;
    // Advance past vsize (field 23) to rss (field 24)
    it.next()?;
    let rss_pages = it.next().and_then(|v| v.parse::<i64>().ok()).unwrap_or(0);

    Some(BorrowedStat {
        comm,
        state_char,
        ppid,
        nice,
        starttime_ticks,
        rss_pages,
    })
}

#[cfg(target_os = "linux")]
#[inline]
fn resolve_proc_name_at(
    proc_fd: libc::c_int,
    pid: i32,
    comm: &str,
    buf: &mut [u8; 2048],
) -> String {
    if comm.len() < 15 {
        return comm.to_string();
    }
    let mut cbuf = [0u8; 48];
    let cpath = build_rel_proc_cpath(pid, Some(b"cmdline"), &mut cbuf);
    let Some(raw) = read_proc_at_stack(proc_fd, cpath, buf) else {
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

#[cfg(target_os = "linux")]
fn discover_real_proc_chunk(
    proc_fd: libc::c_int,
    pids: &[i32],
    workload: &str,
    webrtc_browser_call: bool,
    target_pids: &HashSet<i32>,
    need_bg: bool,
    cache_snapshot: &HashMap<(i32, u64), CachedProcMeta>,
) -> (
    Vec<DiscoveredCandidate>,
    Vec<DiscoveredCandidate>,
    Vec<((i32, u64), CachedProcMeta)>,
) {
    let mut target_candidates = Vec::new();
    let mut bg_candidates = if need_bg {
        Vec::with_capacity(pids.len())
    } else {
        Vec::new()
    };
    let mut new_cache_entries: Vec<((i32, u64), CachedProcMeta)> = Vec::new();
    let mut stat_buf = [0u8; 2048];
    let mut cmd_buf = [0u8; 2048];
    let mut cbuf = [0u8; 48];
    let mut st: libc::stat = unsafe { std::mem::zeroed() };

    for &pid in pids {
        let dir_cstr = build_rel_proc_cpath(pid, None, &mut cbuf);
        let rc = unsafe { libc::fstatat(proc_fd, dir_cstr.as_ptr(), &mut st, 0) };
        if rc != 0 || st.st_uid == 0 {
            continue;
        }

        let stat_cstr = build_rel_proc_cpath(pid, Some(b"stat"), &mut cbuf);
        let Some(bytes) = read_proc_at_stack(proc_fd, stat_cstr, &mut stat_buf) else {
            continue;
        };
        let Ok(s) = std::str::from_utf8(bytes) else {
            continue;
        };
        let Some(stat) = parse_pid_stat_borrowed(s) else {
            continue;
        };

        if stat.state_char == 'Z' {
            continue;
        }

        let cache_key = (pid, stat.starttime_ticks);
        let (cached_ref, fresh_tuple) = match cache_snapshot.get(&cache_key) {
            Some(cached) if cached.raw_comm == stat.comm => (Some(cached), None),
            _ => {
                let resolved = if stat.comm.len() < 15
                    || ((pid == 2 || stat.ppid == 2) && stat.rss_pages == 0)
                {
                    stat.comm.to_string()
                } else {
                    resolve_proc_name_at(proc_fd, pid, stat.comm, &mut cmd_buf)
                };
                let prot = is_protected_internal(&resolved);
                let bucket = if prot {
                    None
                } else {
                    match_bucket_internal(&resolved)
                };
                new_cache_entries.push((
                    cache_key,
                    CachedProcMeta {
                        raw_comm: stat.comm.to_string(),
                        resolved_name: resolved.clone(),
                        is_protected: prot,
                        matched_bucket: bucket,
                    },
                ));
                (None, Some((resolved, prot, bucket)))
            }
        };

        let (is_prot, matched_bucket) = if let Some(c) = cached_ref {
            (c.is_protected, c.matched_bucket)
        } else {
            let Some((_, prot, bucket)) = fresh_tuple.as_ref() else {
                continue;
            };
            (*prot, *bucket)
        };

        if is_prot {
            continue;
        }

        let is_target = target_pids.contains(&pid) || matched_bucket == Some(workload);
        if !is_target && (!need_bg || (webrtc_browser_call && matched_bucket == Some("BROWSING"))) {
            continue;
        }

        let name = if let Some(c) = cached_ref {
            c.resolved_name.clone()
        } else {
            fresh_tuple.map(|(n, _, _)| n).unwrap_or_default()
        };

        let cand = DiscoveredCandidate {
            pid,
            name,
            starttime_ticks: stat.starttime_ticks,
            nice: stat.nice,
        };

        if is_target {
            target_candidates.push(cand);
        } else {
            bg_candidates.push(cand);
        }
    }

    (target_candidates, bg_candidates, new_cache_entries)
}

fn discover_candidates_chunk(
    proc_root: &Path,
    pids: &[(i32, String)],
    workload: &str,
    webrtc_browser_call: bool,
    target_pids: &HashSet<i32>,
) -> (Vec<DiscoveredCandidate>, Vec<DiscoveredCandidate>) {
    let mut target_candidates = Vec::new();
    let mut bg_candidates = Vec::with_capacity(pids.len());
    let mut scratch: Vec<u8> = Vec::with_capacity(4096);
    let mut path_buf: PathBuf = proc_root.to_path_buf();

    for (pid, name_str) in pids {
        path_buf.push(name_str);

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

        // Skip zombies (matches psutil.ZombieProcess -> is_protected True)
        if stat.state_char == 'Z' {
            path_buf.pop();
            continue;
        }

        let name = if stat.comm.len() < 15 || ((*pid == 2 || stat.ppid == 2) && stat.rss_pages == 0)
        {
            stat.comm.clone()
        } else {
            path_buf.push("cmdline");
            let resolved = resolve_proc_name_buf(&path_buf, &stat.comm, &mut scratch);
            path_buf.pop();
            resolved
        };

        // Check protected name vocabulary before reading /proc/<pid>/status
        if is_protected_internal(&name) {
            path_buf.pop();
            continue;
        }

        // Verify real UID != 0 via /proc/<pid>/status (matches proc.username() == "root")
        path_buf.push("status");
        let is_root = match read_proc_into(&path_buf, &mut scratch) {
            Some(bytes) => parse_real_uid_from_status(bytes) == Some(0),
            None => {
                path_buf.pop();
                path_buf.pop();
                continue;
            }
        };
        path_buf.pop();
        path_buf.pop();

        if is_root {
            continue;
        }

        let matched_bucket = match_bucket_internal(&name);
        let is_target = target_pids.contains(pid) || matched_bucket == Some(workload);

        let cand = DiscoveredCandidate {
            pid: *pid,
            name,
            starttime_ticks: stat.starttime_ticks,
            nice: stat.nice,
        };

        if is_target {
            target_candidates.push(cand);
        } else if webrtc_browser_call && matched_bucket == Some("BROWSING") {
            // Do not depress sibling browser helpers when WebRTC call runs inside a browser carrier.
            continue;
        } else {
            bg_candidates.push(cand);
        }
    }

    (target_candidates, bg_candidates)
}

#[cfg(target_os = "linux")]
type RealProcPart = (
    Vec<DiscoveredCandidate>,
    Vec<DiscoveredCandidate>,
    Vec<((i32, u64), CachedProcMeta)>,
);

#[cfg(target_os = "linux")]
struct RealProcJob {
    proc_fd: libc::c_int,
    pids: Vec<i32>,
    workload: String,
    webrtc_browser_call: bool,
    target_pids: HashSet<i32>,
    need_bg: bool,
    ranges: Vec<(usize, usize)>,
}

#[cfg(target_os = "linux")]
struct RealProcPoolState {
    generation: u64,
    job: Option<Arc<RealProcJob>>,
    worker_results: Vec<Option<RealProcPart>>,
    done_workers: usize,
}

#[cfg(target_os = "linux")]
struct RealProcPool {
    dispatch_lock: Mutex<()>,
    num_bg_workers: usize,
    shared: Arc<(Mutex<RealProcPoolState>, Condvar, Condvar)>,
}

#[cfg(target_os = "linux")]
static REAL_PROC_POOL: Lazy<RealProcPool> = Lazy::new(|| {
    let max_threads = std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(4)
        .clamp(4, 8);
    let num_bg = max_threads - 1;
    let shared = Arc::new((
        Mutex::new(RealProcPoolState {
            generation: 0,
            job: None,
            worker_results: (0..num_bg).map(|_| None).collect(),
            done_workers: 0,
        }),
        Condvar::new(),
        Condvar::new(),
    ));
    for worker_idx in 0..num_bg {
        let shared_w = Arc::clone(&shared);
        let _ = std::thread::Builder::new()
            .name(format!("focusos-act-{}", worker_idx))
            .spawn(move || {
                let (lock, work_cv, done_cv) = &*shared_w;
                let mut seen_gen = 0u64;
                loop {
                    let job = {
                        let mut guard = lock.lock().unwrap_or_else(|e| e.into_inner());
                        while guard.generation == seen_gen {
                            guard = work_cv.wait(guard).unwrap_or_else(|e| e.into_inner());
                        }
                        seen_gen = guard.generation;
                        guard.job.clone()
                    };

                    let res = if let Some(j) = job {
                        let (start, end) = j.ranges.get(worker_idx).copied().unwrap_or((0, 0));
                        if start < end {
                            let cache_guard = LIVE_PROC_META_CACHE
                                .read()
                                .unwrap_or_else(|e| e.into_inner());
                            discover_real_proc_chunk(
                                j.proc_fd,
                                &j.pids[start..end],
                                &j.workload,
                                j.webrtc_browser_call,
                                &j.target_pids,
                                j.need_bg,
                                &cache_guard,
                            )
                        } else {
                            (Vec::new(), Vec::new(), Vec::new())
                        }
                    } else {
                        (Vec::new(), Vec::new(), Vec::new())
                    };

                    let mut guard = lock.lock().unwrap_or_else(|e| e.into_inner());
                    guard.worker_results[worker_idx] = Some(res);
                    guard.done_workers += 1;
                    if guard.done_workers >= num_bg {
                        done_cv.notify_one();
                    }
                }
            });
    }
    RealProcPool {
        dispatch_lock: Mutex::new(()),
        num_bg_workers: num_bg,
        shared,
    }
});

/// Discovers non-protected, non-root target and background process candidates from `proc_root`.
pub(crate) fn discover_candidates_core(
    proc_root: &Path,
    workload: &str,
    target_pids: &HashSet<i32>,
    need_bg: bool,
) -> (Vec<DiscoveredCandidate>, Vec<DiscoveredCandidate>) {
    let is_real_proc = proc_root == Path::new("/proc");
    let webrtc_browser_call = workload == "VIDEO_CALL" && !target_pids.is_empty();

    #[cfg(target_os = "linux")]
    if is_real_proc {
        let mut pids: Vec<i32> = Vec::with_capacity(512);
        let dir_ptr = unsafe { libc::opendir(b"/proc\0".as_ptr() as *const libc::c_char) };
        if dir_ptr.is_null() {
            return (Vec::new(), Vec::new());
        }
        let proc_fd = unsafe { libc::dirfd(dir_ptr) };
        loop {
            let ent = unsafe { libc::readdir(dir_ptr) };
            if ent.is_null() {
                break;
            }
            let d_name = unsafe { CStr::from_ptr((*ent).d_name.as_ptr()) }.to_bytes();
            if d_name.is_empty() || !d_name.iter().all(|b| b.is_ascii_digit()) {
                continue;
            }
            if let Some(pid_u64) = parse_u64_ascii(d_name) {
                let pid = pid_u64 as i32;
                if pid >= 10 {
                    pids.push(pid);
                }
            }
        }

        let (target_candidates, bg_candidates, cache_updates) = if pids.len() < 128 {
            let cache_guard = LIVE_PROC_META_CACHE
                .read()
                .unwrap_or_else(|e| e.into_inner());
            discover_real_proc_chunk(
                proc_fd,
                &pids,
                workload,
                webrtc_browser_call,
                target_pids,
                need_bg,
                &cache_guard,
            )
        } else if let Ok(_busy) = REAL_PROC_POOL.dispatch_lock.try_lock() {
            let total_workers = REAL_PROC_POOL.num_bg_workers + 1;
            let n_pids = pids.len();
            let chunk_size = n_pids.div_ceil(total_workers);
            let caller_end = chunk_size.min(n_pids);
            let mut ranges = Vec::with_capacity(REAL_PROC_POOL.num_bg_workers);
            let mut pos = caller_end;
            for _ in 0..REAL_PROC_POOL.num_bg_workers {
                let end = (pos + chunk_size).min(n_pids);
                ranges.push((pos, end));
                pos = end;
            }

            let job = Arc::new(RealProcJob {
                proc_fd,
                pids,
                workload: workload.to_string(),
                webrtc_browser_call,
                target_pids: target_pids.clone(),
                need_bg,
                ranges,
            });
            let (lock, work_cv, done_cv) = &*REAL_PROC_POOL.shared;
            {
                let mut guard = lock.lock().unwrap_or_else(|e| e.into_inner());
                for slot in &mut guard.worker_results {
                    *slot = None;
                }
                guard.done_workers = 0;
                guard.job = Some(Arc::clone(&job));
                guard.generation += 1;
                work_cv.notify_all();
            }

            let (mut target_acc, mut bg_acc, mut cache_acc) = {
                let cache_guard = LIVE_PROC_META_CACHE
                    .read()
                    .unwrap_or_else(|e| e.into_inner());
                discover_real_proc_chunk(
                    proc_fd,
                    &job.pids[..caller_end],
                    &job.workload,
                    webrtc_browser_call,
                    &job.target_pids,
                    need_bg,
                    &cache_guard,
                )
            };

            let parts: Vec<Option<RealProcPart>> = {
                let mut guard = lock.lock().unwrap_or_else(|e| e.into_inner());
                while guard.done_workers < REAL_PROC_POOL.num_bg_workers {
                    guard = done_cv.wait(guard).unwrap_or_else(|e| e.into_inner());
                }
                guard.job = None;
                guard.worker_results.iter_mut().map(|s| s.take()).collect()
            };

            for part_opt in parts {
                if let Some((mut t, mut b, mut c)) = part_opt {
                    target_acc.append(&mut t);
                    bg_acc.append(&mut b);
                    cache_acc.append(&mut c);
                }
            }
            (target_acc, bg_acc, cache_acc)
        } else {
            let max_threads = std::thread::available_parallelism()
                .map(|n| n.get())
                .unwrap_or(4)
                .clamp(2, 6);
            let workers = if pids.len() >= 256 {
                max_threads
            } else {
                max_threads.min(4)
            };
            let cache_guard = LIVE_PROC_META_CACHE
                .read()
                .unwrap_or_else(|e| e.into_inner());
            let chunk_size = pids.len().div_ceil(workers);
            let chunks: Vec<&[i32]> = pids.chunks(chunk_size).collect();
            let cache_ref: &HashMap<(i32, u64), CachedProcMeta> = &cache_guard;
            let mut parts: Vec<RealProcPart> = Vec::with_capacity(chunks.len());

            std::thread::scope(|s| {
                let mut handles = Vec::with_capacity(chunks.len().saturating_sub(1));
                for chunk in &chunks[1..] {
                    handles.push(s.spawn(move || {
                        discover_real_proc_chunk(
                            proc_fd,
                            chunk,
                            workload,
                            webrtc_browser_call,
                            target_pids,
                            need_bg,
                            cache_ref,
                        )
                    }));
                }
                parts.push(discover_real_proc_chunk(
                    proc_fd,
                    chunks[0],
                    workload,
                    webrtc_browser_call,
                    target_pids,
                    need_bg,
                    cache_ref,
                ));
                for h in handles {
                    parts.push(h.join().unwrap_or_default());
                }
            });

            let mut target_acc = Vec::new();
            let mut bg_acc = Vec::new();
            let mut cache_acc = Vec::new();
            for (mut t, mut b, mut c) in parts {
                target_acc.append(&mut t);
                bg_acc.append(&mut b);
                cache_acc.append(&mut c);
            }
            (target_acc, bg_acc, cache_acc)
        };
        unsafe { libc::closedir(dir_ptr) };

        if !cache_updates.is_empty() {
            let mut write_guard = LIVE_PROC_META_CACHE
                .write()
                .unwrap_or_else(|e| e.into_inner());
            if write_guard.len() > 2048 {
                write_guard.clear();
            }
            for (k, v) in cache_updates {
                write_guard.insert(k, v);
            }
        }
        return (target_candidates, bg_candidates);
    }

    let _ = is_real_proc;
    let Ok(entries) = fs::read_dir(proc_root) else {
        return (Vec::new(), Vec::new());
    };

    let mut pids: Vec<(i32, String)> = Vec::with_capacity(256);
    for entry in entries.flatten() {
        let fname = entry.file_name();
        let Some(name_str) = fname.to_str() else {
            continue;
        };
        if name_str.is_empty() || !name_str.bytes().all(|b| b.is_ascii_digit()) {
            continue;
        }
        let Ok(pid) = name_str.parse::<i32>() else {
            continue;
        };
        if pid < 10 {
            continue;
        }
        pids.push((pid, name_str.to_owned()));
    }

    let workers = if pids.len() >= 512 {
        4
    } else if pids.len() >= 256 {
        2
    } else {
        1
    };

    if workers == 1 {
        return discover_candidates_chunk(
            proc_root,
            &pids,
            workload,
            webrtc_browser_call,
            target_pids,
        );
    }

    let chunk_size = pids.len().div_ceil(workers);
    let chunks: Vec<&[(i32, String)]> = pids.chunks(chunk_size).collect();
    let mut parts: Vec<(Vec<DiscoveredCandidate>, Vec<DiscoveredCandidate>)> =
        Vec::with_capacity(chunks.len());

    std::thread::scope(|s| {
        let mut handles = Vec::with_capacity(chunks.len().saturating_sub(1));
        for chunk in &chunks[1..] {
            handles.push(s.spawn(move || {
                discover_candidates_chunk(
                    proc_root,
                    chunk,
                    workload,
                    webrtc_browser_call,
                    target_pids,
                )
            }));
        }
        parts.push(discover_candidates_chunk(
            proc_root,
            chunks[0],
            workload,
            webrtc_browser_call,
            target_pids,
        ));
        for h in handles {
            parts.push(h.join().unwrap_or_default());
        }
    });

    let mut target_candidates = Vec::new();
    let mut bg_candidates = Vec::new();
    for (mut t, mut b) in parts {
        target_candidates.append(&mut t);
        bg_candidates.append(&mut b);
    }
    (target_candidates, bg_candidates)
}

#[allow(clippy::too_many_arguments)]
fn apply_policy_batch_core(
    proc_root: &Path,
    workload: &str,
    target_nice: i32,
    bg_nice: i32,
    affinity_pin: bool,
    fg_cores: &[usize],
    bg_cores: &[usize],
    io_priority_high: bool,
    target_pids: &HashSet<i32>,
    tracked_pids: &HashSet<i32>,
    has_cap_sys_nice: bool,
    clk_tck: f64,
    dry_run: bool,
) -> (Vec<ActionRecord>, Vec<SavedOriginalEntry>) {
    let safe_tck = if clk_tck.is_finite() && clk_tck > 0.0 {
        clk_tck
    } else {
        100.0
    };
    let boot_time = get_boot_time_sec(proc_root);

    let (target_candidates, bg_candidates) =
        discover_candidates_core(proc_root, workload, target_pids, bg_nice != 0);

    let mut actions_log: Vec<ActionRecord> =
        Vec::with_capacity(target_candidates.len() + bg_candidates.len());
    let mut newly_saved: Vec<SavedOriginalEntry> = Vec::new();
    let mut tracked_local: HashSet<i32> = tracked_pids.clone();
    let mut scratch: Vec<u8> = Vec::with_capacity(4096);
    let mut path_buf: PathBuf = proc_root.to_path_buf();
    let actuation_mode = ActuationMode::from_request(has_cap_sys_nice, dry_run);

    let mut fg_nice_denied = false;

    for cand in &target_candidates {
        if target_nice == 0 {
            continue;
        }

        // Verify /proc/<pid>/stat starttime_ticks right before mutating (anti-PID reuse)
        let Some(live_stat) = read_pid_stat_reused(&mut path_buf, cand.pid, &mut scratch) else {
            continue;
        };
        if live_stat.state_char == 'Z' || live_stat.starttime_ticks != cand.starttime_ticks {
            continue;
        }

        let old_nice = live_stat.nice as i32;
        let already_tracked = tracked_local.contains(&cand.pid);
        let captured = if !already_tracked {
            let create_time = boot_time + (live_stat.starttime_ticks as f64) / safe_tck;
            let original_affinity = if dry_run {
                Vec::new()
            } else {
                get_cpu_affinity_os(cand.pid)
            };
            let original_ionice = if dry_run {
                None
            } else {
                get_ioprio_os(cand.pid)
            };
            Some(SavedOriginalEntry {
                pid: cand.pid,
                name: cand.name.clone(),
                create_time,
                starttime_ticks: live_stat.starttime_ticks,
                original_nice: old_nice,
                original_affinity,
                original_ionice,
            })
        } else {
            None
        };

        #[cfg(target_os = "linux")]
        let requested_ioprio = io_priority_high.then_some((IOPRIO_CLASS_BE, 0));
        #[cfg(not(target_os = "linux"))]
        let requested_ioprio = None;
        let requested_affinity = (affinity_pin && !fg_cores.is_empty()).then_some(fg_cores);
        let outcome = mutate_and_verify(
            proc_root,
            cand.pid,
            old_nice,
            target_nice,
            requested_affinity,
            requested_ioprio,
            actuation_mode,
        );

        if target_nice < 0
            && !outcome.verified
            && (outcome.reason.contains("AccessDenied")
                || actuation_mode == ActuationMode::AdvisoryOnly)
        {
            fg_nice_denied = true;
        }
        if outcome.applied || actuation_mode == ActuationMode::DryRun {
            if let Some(entry) = captured {
                tracked_local.insert(cand.pid);
                newly_saved.push(entry);
            }
        }
        actions_log.push(ActionRecord {
            pid: cand.pid,
            process_name: cand.name.clone(),
            workload: workload.to_string(),
            action: format!("nice -> {}", target_nice),
            old_value: old_nice.to_string(),
            new_value: target_nice.to_string(),
            reason: if outcome.verified && outcome.applied {
                format!("Target process for {}; kernel readback verified", workload)
            } else {
                outcome.reason
            },
            success: outcome.applied && outcome.verified,
            applied: outcome.applied,
            verified: outcome.verified,
            status: outcome.status,
        });
    }

    // Avoid one-sided or irreversible background depression when foreground boost was denied
    // or when target_nice >= 0 without CAP_SYS_NICE (non-root Linux cannot restore +nice -> 0).
    let allow_bg_depress = bg_nice != 0
        && !fg_nice_denied
        && (has_cap_sys_nice || (target_nice < 0 && !target_candidates.is_empty()));

    if allow_bg_depress {
        for cand in &bg_candidates {
            if cand.nice >= bg_nice as i64 {
                continue;
            }
            // Verify /proc/<pid>/stat starttime_ticks right before mutating (anti-PID reuse)
            let Some(live_stat) = read_pid_stat_reused(&mut path_buf, cand.pid, &mut scratch)
            else {
                continue;
            };
            if live_stat.state_char == 'Z' || live_stat.starttime_ticks != cand.starttime_ticks {
                continue;
            }

            let old_nice = live_stat.nice as i32;
            if old_nice >= bg_nice {
                continue;
            }

            let already_tracked = tracked_local.contains(&cand.pid);
            let captured = if !already_tracked {
                let create_time = boot_time + (live_stat.starttime_ticks as f64) / safe_tck;
                let original_affinity = if dry_run {
                    Vec::new()
                } else {
                    get_cpu_affinity_os(cand.pid)
                };
                let original_ionice = if dry_run {
                    None
                } else {
                    get_ioprio_os(cand.pid)
                };
                Some(SavedOriginalEntry {
                    pid: cand.pid,
                    name: cand.name.clone(),
                    create_time,
                    starttime_ticks: live_stat.starttime_ticks,
                    original_nice: old_nice,
                    original_affinity,
                    original_ionice,
                })
            } else {
                None
            };

            #[cfg(target_os = "linux")]
            let requested_ioprio = io_priority_high.then_some((IOPRIO_CLASS_IDLE, 0));
            #[cfg(not(target_os = "linux"))]
            let requested_ioprio = None;
            let requested_affinity = (affinity_pin && !bg_cores.is_empty()).then_some(bg_cores);
            let outcome = mutate_and_verify(
                proc_root,
                cand.pid,
                old_nice,
                bg_nice,
                requested_affinity,
                requested_ioprio,
                actuation_mode,
            );

            if outcome.applied || actuation_mode == ActuationMode::DryRun {
                if let Some(entry) = captured {
                    tracked_local.insert(cand.pid);
                    newly_saved.push(entry);
                }
            }
            actions_log.push(ActionRecord {
                pid: cand.pid,
                process_name: cand.name.clone(),
                workload: workload.to_string(),
                action: format!("depress_nice -> {}", bg_nice),
                old_value: old_nice.to_string(),
                new_value: bg_nice.to_string(),
                reason: if outcome.verified && outcome.applied {
                    format!(
                        "Background process during {}; kernel readback verified",
                        workload
                    )
                } else {
                    outcome.reason
                },
                success: outcome.applied && outcome.verified,
                applied: outcome.applied,
                verified: outcome.verified,
                status: outcome.status,
            });
        }
    }

    (actions_log, newly_saved)
}

/// Restores a batch of tracked processes after verifying `/proc/<pid>/stat` identity (starttime_ticks / create_time).
/// Returns `(pid, restored_ok, should_delete_from_db)` for each request.
fn restore_batch_core(
    proc_root: &Path,
    requests: &[RestoreRequest],
    clk_tck: f64,
    dry_run: bool,
) -> Vec<(i32, bool, bool)> {
    let safe_tck = if clk_tck.is_finite() && clk_tck > 0.0 {
        clk_tck
    } else {
        100.0
    };
    let boot_time = get_boot_time_sec(proc_root);
    let mut results = Vec::with_capacity(requests.len());
    let mut scratch: Vec<u8> = Vec::with_capacity(4096);
    let mut path_buf: PathBuf = proc_root.to_path_buf();

    for req in requests {
        let Some(live_stat) = read_pid_stat_reused(&mut path_buf, req.pid, &mut scratch) else {
            results.push((req.pid, false, true));
            continue;
        };
        if live_stat.state_char == 'Z' {
            results.push((req.pid, false, true));
            continue;
        }

        // Anti-PID reuse verification
        let identity_ok = if let Some(expected_st) = req.expected_starttime_ticks {
            live_stat.starttime_ticks == expected_st
        } else {
            let live_create_time = boot_time + (live_stat.starttime_ticks as f64) / safe_tck;
            (live_create_time - req.expected_create_time).abs() <= 1.0
        };
        if !identity_ok {
            results.push((req.pid, false, true));
            continue;
        }

        let mut setters_ok = true;
        if !dry_run && live_stat.nice != req.original_nice as i64 {
            match set_nice_os(req.pid, req.original_nice) {
                Ok(()) => {}
                Err(SyscallErr::NoSuchProcess) => {
                    results.push((req.pid, false, true));
                    continue;
                }
                Err(SyscallErr::AccessDenied) => {
                    setters_ok = false;
                }
                Err(_) => {
                    setters_ok = false;
                }
            }
        }

        if !dry_run && !req.original_affinity.is_empty() {
            setters_ok &= set_cpu_affinity_os(req.pid, &req.original_affinity).is_ok();
        }

        if !dry_run {
            if let Some((ioclass, ioval)) = req.original_ionice {
                setters_ok &= set_ioprio_os(req.pid, ioclass, ioval).is_ok();
            }
        }

        let verified = if dry_run {
            true
        } else {
            let nice_ok = read_pid_stat_reused(&mut path_buf, req.pid, &mut scratch)
                .map(|stat| stat.nice == req.original_nice as i64)
                .unwrap_or(false);
            let affinity_ok = req.original_affinity.is_empty()
                || get_cpu_affinity_os(req.pid) == req.original_affinity;
            let ionice_ok = req
                .original_ionice
                .map(|expected| get_ioprio_os(req.pid) == Some(expected))
                .unwrap_or(true);
            nice_ok && affinity_ok && ionice_ok
        };

        if setters_ok && verified {
            results.push((req.pid, true, true));
        } else {
            results.push((req.pid, false, false));
        }
    }

    results
}

#[pyfunction]
#[pyo3(signature = (workload, target_pids=vec![], proc_root="/proc"))]
pub fn discover_policy_candidates_rs(
    py: Python<'_>,
    workload: &str,
    target_pids: Vec<i32>,
    proc_root: &str,
) -> PyResult<(Py<PyList>, Py<PyList>)> {
    let workload_owned = workload.to_string();
    let root_path = PathBuf::from(proc_root);
    let target_set: HashSet<i32> = target_pids.into_iter().collect();

    let (targets, bgs) = py
        .allow_threads(|| discover_candidates_core(&root_path, &workload_owned, &target_set, true));

    let py_targets = PyList::empty(py);
    for c in targets {
        let d = PyDict::new(py);
        d.set_item("pid", c.pid)?;
        d.set_item("name", c.name)?;
        d.set_item("starttime_ticks", c.starttime_ticks)?;
        d.set_item("nice", c.nice)?;
        py_targets.append(d)?;
    }

    let py_bgs = PyList::empty(py);
    for c in bgs {
        let d = PyDict::new(py);
        d.set_item("pid", c.pid)?;
        d.set_item("name", c.name)?;
        d.set_item("starttime_ticks", c.starttime_ticks)?;
        d.set_item("nice", c.nice)?;
        py_bgs.append(d)?;
    }

    Ok((py_targets.unbind(), py_bgs.unbind()))
}

#[pyfunction]
#[allow(clippy::too_many_arguments)]
#[pyo3(signature = (
    workload,
    target_nice,
    bg_nice,
    affinity_pin,
    fg_cores,
    bg_cores,
    io_priority_high,
    target_pids,
    tracked_pids,
    has_cap_sys_nice,
    clk_tck=100.0,
    proc_root="/proc",
    dry_run=false
))]
pub fn apply_policy_batch_rs(
    py: Python<'_>,
    workload: &str,
    target_nice: i32,
    bg_nice: i32,
    affinity_pin: bool,
    fg_cores: Vec<usize>,
    bg_cores: Vec<usize>,
    io_priority_high: bool,
    target_pids: Vec<i32>,
    tracked_pids: Vec<i32>,
    has_cap_sys_nice: bool,
    clk_tck: f64,
    proc_root: &str,
    dry_run: bool,
) -> PyResult<(Py<PyList>, Py<PyList>)> {
    let workload_owned = workload.to_string();
    let root_path = PathBuf::from(proc_root);
    let target_set: HashSet<i32> = target_pids.into_iter().collect();
    let tracked_set: HashSet<i32> = tracked_pids.into_iter().collect();

    let (actions, saved) = py.allow_threads(|| {
        apply_policy_batch_core(
            &root_path,
            &workload_owned,
            target_nice,
            bg_nice,
            affinity_pin,
            &fg_cores,
            &bg_cores,
            io_priority_high,
            &target_set,
            &tracked_set,
            has_cap_sys_nice,
            clk_tck,
            dry_run,
        )
    });

    let k_pid = PyString::intern(py, "pid");
    let k_process_name = PyString::intern(py, "process_name");
    let k_workload = PyString::intern(py, "workload");
    let k_action = PyString::intern(py, "action");
    let k_old_value = PyString::intern(py, "old_value");
    let k_new_value = PyString::intern(py, "new_value");
    let k_reason = PyString::intern(py, "reason");
    let k_success = PyString::intern(py, "success");
    let k_applied = PyString::intern(py, "applied");
    let k_verified = PyString::intern(py, "verified");
    let k_status = PyString::intern(py, "status");

    let py_actions = PyList::empty(py);
    for a in actions {
        let d = PyDict::new(py);
        d.set_item(&k_pid, a.pid)?;
        d.set_item(&k_process_name, a.process_name)?;
        d.set_item(&k_workload, a.workload)?;
        d.set_item(&k_action, a.action)?;
        d.set_item(&k_old_value, a.old_value)?;
        d.set_item(&k_new_value, a.new_value)?;
        d.set_item(&k_reason, a.reason)?;
        d.set_item(&k_success, a.success)?;
        d.set_item(&k_applied, a.applied)?;
        d.set_item(&k_verified, a.verified)?;
        d.set_item(&k_status, a.status)?;
        py_actions.append(d)?;
    }

    let k_name = PyString::intern(py, "name");
    let k_create_time = PyString::intern(py, "create_time");
    let k_starttime_ticks = PyString::intern(py, "starttime_ticks");
    let k_original_nice = PyString::intern(py, "original_nice");
    let k_original_affinity = PyString::intern(py, "original_affinity");
    let k_original_ionice = PyString::intern(py, "original_ionice");

    let py_saved = PyList::empty(py);
    for s in saved {
        let d = PyDict::new(py);
        d.set_item(&k_pid, s.pid)?;
        d.set_item(&k_name, s.name)?;
        d.set_item(&k_create_time, s.create_time)?;
        d.set_item(&k_starttime_ticks, s.starttime_ticks)?;
        d.set_item(&k_original_nice, s.original_nice)?;
        d.set_item(&k_original_affinity, s.original_affinity)?;
        match s.original_ionice {
            Some((cls, val)) => d.set_item(&k_original_ionice, vec![cls, val])?,
            None => d.set_item(&k_original_ionice, py.None())?,
        }
        py_saved.append(d)?;
    }

    Ok((py_actions.unbind(), py_saved.unbind()))
}

type PyRestoreEntry = (i32, f64, Option<u64>, i32, Vec<usize>, Option<(i32, i32)>);

#[pyfunction]
#[pyo3(signature = (entries, clk_tck=100.0, proc_root="/proc", dry_run=false))]
pub fn restore_batch_rs(
    py: Python<'_>,
    entries: Vec<PyRestoreEntry>,
    clk_tck: f64,
    proc_root: &str,
    dry_run: bool,
) -> Vec<(i32, bool, bool)> {
    let root_path = PathBuf::from(proc_root);
    let reqs: Vec<RestoreRequest> = entries
        .into_iter()
        .map(
            |(
                pid,
                expected_create_time,
                expected_starttime_ticks,
                original_nice,
                original_affinity,
                original_ionice,
            )| RestoreRequest {
                pid,
                expected_create_time,
                expected_starttime_ticks,
                original_nice,
                original_affinity,
                original_ionice,
            },
        )
        .collect();

    py.allow_threads(|| restore_batch_core(&root_path, &reqs, clk_tck, dry_run))
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::process::Command;

    fn write_fake_proc(
        root: &Path,
        pid: i32,
        comm: &str,
        state: char,
        nice: i64,
        starttime: u64,
        uid: u32,
        cmdline: Option<&str>,
    ) {
        let dir = root.join(pid.to_string());
        fs::create_dir_all(&dir).unwrap();
        let stat = format!(
            "{} ({}) {} 1 1 1 0 -1 4194304 10 0 0 0 100 50 0 0 20 {} 1 0 {} 1048576 1024 18446744073709551615\n",
            pid, comm, state, nice, starttime
        );
        fs::write(dir.join("stat"), stat).unwrap();
        let status = format!(
            "Name:\t{}\nState:\t{} (running)\nPid:\t{}\nPPid:\t1\nUid:\t{}\t{}\t{}\t{}\n",
            comm, state, pid, uid, uid, uid, uid
        );
        fs::write(dir.join("status"), status).unwrap();
        if let Some(cmd) = cmdline {
            let mut bytes = cmd.as_bytes().to_vec();
            bytes.push(0);
            fs::write(dir.join("cmdline"), bytes).unwrap();
        }
    }

    fn init_fake_root(name: &str) -> PathBuf {
        let base = std::env::temp_dir().join(format!(
            "focusos_actuation_test_{}_{}",
            name,
            std::process::id()
        ));
        let _ = fs::remove_dir_all(&base);
        fs::create_dir_all(&base).unwrap();
        fs::write(base.join("stat"), "cpu 100 0 50 1000\nbtime 1700000000\n").unwrap();
        base
    }

    #[test]
    fn test_discover_candidates_uid_protected_and_webrtc() {
        let root = init_fake_root("discover");
        // pid < 10 -> skipped
        write_fake_proc(&root, 5, "worker", 'S', 0, 100, 1000, None);
        // root-owned (Uid: 0) -> skipped
        write_fake_proc(&root, 100, "code", 'S', 0, 100, 0, None);
        // protected name -> skipped
        write_fake_proc(&root, 101, "cognios-daemon", 'S', 0, 100, 1000, None);
        write_fake_proc(&root, 102, "systemd", 'S', 0, 100, 1000, None);
        // zombie -> skipped
        write_fake_proc(&root, 103, "worker_z", 'Z', 0, 100, 1000, None);
        // WebRTC target browser PID
        write_fake_proc(&root, 200, "google-chrome", 'R', 0, 500, 1000, None);
        // Sibling browser helper (must NOT be depressed under VIDEO_CALL with target_pids)
        write_fake_proc(&root, 201, "google-chrome", 'S', 0, 501, 1000, None);
        // Unrelated background worker
        write_fake_proc(&root, 202, "bg_indexer", 'S', 0, 502, 1000, None);

        let targets_in: HashSet<i32> = [200].into_iter().collect();
        let (targets, bgs) = discover_candidates_core(&root, "VIDEO_CALL", &targets_in, true);

        assert_eq!(targets.len(), 1);
        assert_eq!(targets[0].pid, 200);
        assert_eq!(bgs.len(), 1);
        assert_eq!(bgs[0].pid, 202);

        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn test_pid_reuse_starttime_guard_in_restore() {
        let root = init_fake_root("pid_reuse");
        write_fake_proc(&root, 400, "bg_worker", 'S', 5, 9999, 1000, None);

        // Request expects starttime_ticks = 1234 -> mismatch -> must NOT restore, must mark remove_db=true
        let reqs = vec![RestoreRequest {
            pid: 400,
            expected_create_time: 1700000012.34,
            expected_starttime_ticks: Some(1234),
            original_nice: 0,
            original_affinity: vec![0, 1],
            original_ionice: Some((2, 4)),
        }];
        let res = restore_batch_core(&root, &reqs, 100.0, true);
        assert_eq!(res, vec![(400, false, true)]);

        // Matching starttime_ticks -> restored_ok = true, remove_db = true
        let reqs_ok = vec![RestoreRequest {
            pid: 400,
            expected_create_time: 1700000099.99,
            expected_starttime_ticks: Some(9999),
            original_nice: 0,
            original_affinity: vec![0, 1],
            original_ionice: Some((2, 4)),
        }];
        let res_ok = restore_batch_core(&root, &reqs_ok, 100.0, true);
        assert_eq!(res_ok, vec![(400, true, true)]);

        let _ = fs::remove_dir_all(&root);
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn test_live_child_nice_affinity_and_rollback() {
        let mut child = Command::new("sleep")
            .arg("5")
            .spawn()
            .expect("spawn sleep child");
        let pid = child.id() as i32;

        let mut scratch = Vec::with_capacity(4096);
        let stat_before = read_pid_stat(Path::new("/proc"), pid, &mut scratch).expect("child stat");
        let orig_aff = get_cpu_affinity_os(pid);
        assert!(!orig_aff.is_empty());

        // Non-root users can always raise nice (0 -> 5) and pin affinity to [orig_aff[0]]
        set_nice_os(pid, 5).expect("raise nice on child");
        set_cpu_affinity_os(pid, &[orig_aff[0]]).expect("pin child affinity");

        let stat_after =
            read_pid_stat(Path::new("/proc"), pid, &mut scratch).expect("child stat after");
        assert_eq!(stat_after.nice, 5);
        assert_eq!(get_cpu_affinity_os(pid), vec![orig_aff[0]]);

        // Wrong starttime_ticks must NOT restore affinity
        let bad_req = vec![RestoreRequest {
            pid,
            expected_create_time: 0.0,
            expected_starttime_ticks: Some(stat_before.starttime_ticks.wrapping_add(1)),
            original_nice: 5,
            original_affinity: orig_aff.clone(),
            original_ionice: None,
        }];
        let bad_res = restore_batch_core(Path::new("/proc"), &bad_req, 100.0, false);
        assert_eq!(bad_res, vec![(pid, false, true)]);
        assert_eq!(get_cpu_affinity_os(pid), vec![orig_aff[0]]);

        // Correct starttime_ticks restores affinity cleanly
        let ok_req = vec![RestoreRequest {
            pid,
            expected_create_time: 0.0,
            expected_starttime_ticks: Some(stat_before.starttime_ticks),
            original_nice: 5,
            original_affinity: orig_aff.clone(),
            original_ionice: None,
        }];
        let ok_res = restore_batch_core(Path::new("/proc"), &ok_req, 100.0, false);
        assert_eq!(ok_res, vec![(pid, true, true)]);
        assert_eq!(get_cpu_affinity_os(pid), orig_aff);

        let _ = child.kill();
        let _ = child.wait();
    }

    #[test]
    fn test_actuation_mode_is_a_hard_capability_gate() {
        assert_eq!(
            ActuationMode::from_request(false, false),
            ActuationMode::AdvisoryOnly
        );
        assert_eq!(
            ActuationMode::from_request(true, false),
            ActuationMode::KernelVerified
        );
        assert_eq!(
            ActuationMode::from_request(true, true),
            ActuationMode::DryRun
        );
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn test_advisory_and_dry_run_never_report_applied() {
        let pid = std::process::id() as i32;
        let mut scratch = Vec::with_capacity(512);
        let stat = read_pid_stat(Path::new("/proc"), pid, &mut scratch).expect("self stat");

        let advisory = mutate_and_verify(
            Path::new("/proc"),
            pid,
            stat.nice as i32,
            stat.nice as i32 + 1,
            None,
            None,
            ActuationMode::AdvisoryOnly,
        );
        assert!(!advisory.applied);
        assert!(!advisory.verified);
        assert_eq!(advisory.status, "advisory_only");

        let dry_run = mutate_and_verify(
            Path::new("/proc"),
            pid,
            stat.nice as i32,
            stat.nice as i32 + 1,
            None,
            None,
            ActuationMode::DryRun,
        );
        assert!(!dry_run.applied);
        assert!(!dry_run.verified);
        assert_eq!(dry_run.status, "dry_run");

        let after = read_pid_stat(Path::new("/proc"), pid, &mut scratch).expect("self stat after");
        assert_eq!(after.nice, stat.nice);
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn test_live_nice_change_requires_readback_to_succeed() {
        let mut child = Command::new("sleep")
            .arg("5")
            .spawn()
            .expect("spawn sleep child");
        let pid = child.id() as i32;
        let mut scratch = Vec::with_capacity(512);
        let before = read_pid_stat(Path::new("/proc"), pid, &mut scratch).expect("child stat");
        let target_nice = (before.nice as i32 + 1).min(19);

        let changed = mutate_and_verify(
            Path::new("/proc"),
            pid,
            before.nice as i32,
            target_nice,
            None,
            None,
            ActuationMode::KernelVerified,
        );
        assert!(changed.applied);
        assert!(changed.verified);
        assert_eq!(changed.status, "verified");

        let no_op = mutate_and_verify(
            Path::new("/proc"),
            pid,
            target_nice,
            target_nice,
            None,
            None,
            ActuationMode::KernelVerified,
        );
        assert!(!no_op.applied);
        assert!(no_op.verified);
        assert_eq!(no_op.status, "no_op");

        let _ = child.kill();
        let _ = child.wait();
    }
}
