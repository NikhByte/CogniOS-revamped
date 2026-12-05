"""Semantic workload bucket definitions and process matching rules (Rust PyO3 RegexSet + pure-Python fallback)."""

from __future__ import annotations

import os
import re

from focusos.kernel import get_rust_kernel

ALL_WORKLOAD_CLASSES = (
    "IDLE",
    "CODING",
    "BROWSING",
    "VIDEO_CALL",
    "COMPILATION",
    "GAMING",
    "MEDIA_PROCESSING",
)

WORKLOAD_BUCKETS = {
    "COMPILATION": {
        "gcc", "g++", "cc1", "cc1plus", "clang", "clang++",
        "make", "cmake", "ninja", "rustc", "cargo", "javac",
        "ld", "as", "collect2", "mvn", "gradle", "go"
    },
    "CODING": {
        "code", "code-insiders", "cursor", "pycharm", "idea",
        "sublime_text", "sublime", "vim", "nvim", "emacs",
        "gedit", "kate", "antigravity-ide", "antigravity",
        "python", "python3", "node", "npm", "yarn", "git",
        "bash", "zsh", "fish", "rust-analyzer", "gopls", "pytest",
        "agy", "terminal", "gnome-terminal", "gnome-terminal-server",
        "alacritty", "kitty", "wezterm", "tmux"
    },
    "BROWSING": {
        "chrome", "chromium", "google-chrome", "google-chrome-stable",
        "firefox", "brave", "msedge", "opera", "vivaldi", "epiphany"
    },
    "VIDEO_CALL": {
        "zoom", "teams", "discord", "meet", "slack",
        "skype", "webex", "telegram"
    },
    "GAMING": {
        "steam", "csgo", "dota2", "hl2_linux", "minecraft",
        "lutris", "wine", "proton"
    },
    "MEDIA_PROCESSING": {
        "ffmpeg", "handbrake", "blender", "kdenlive",
        "obs", "vlc"
    },
}

# Critical system/session processes that must NEVER be modified by optimization
PROTECTED_NAMES = {
    "systemd", "init", "kthreadd", "migration", "ksoftirqd", "kworker",
    "rcu_sched", "rcu_preempt", "rcu", "watchdog", "kdevtmpfs", "xorg", "pipewire", "pulseaudio",
    "gnome-shell", "plasmashell", "sddm", "lightdm", "gdm", "wayland",
    "dbus-daemon", "networkmanager", "wireplumber", "mutter", "systemd-resolved",
    "systemd-udevd", "systemd-journald", "polkitd", "accounts-daemon", "irqbalance",
    "mutter-x11-frames", "upowerd"
}

_COMPILED_BUCKET_PATTERNS: list[tuple[str, re.Pattern]] = [
    (
        bucket,
        re.compile(rf"(?:^|[^a-z0-9])(?:{'|'.join(re.escape(t) for t in sorted(tokens))})(?:[^a-z0-9]|$)"),
    )
    for bucket, tokens in WORKLOAD_BUCKETS.items()
]

_COMPILED_PROTECTED_PATTERN: re.Pattern = re.compile(
    rf"(?:^|[^a-z0-9])(?:{'|'.join(re.escape(p) for p in sorted(PROTECTED_NAMES))})(?:[^a-z0-9]|$)"
)


def match_process_to_bucket_py(proc_name: str) -> str | None:
    """Pure-Python reference implementation of delimited token / word-boundary matching."""
    if not proc_name or not isinstance(proc_name, str):
        return None

    name_lower = os.path.basename(proc_name.strip().lower())
    if not name_lower:
        return None

    for bucket, pattern in _COMPILED_BUCKET_PATTERNS:
        if pattern.search(name_lower):
            return bucket

    return None


def match_process_to_bucket_uncompiled_py(proc_name: str) -> str | None:
    """Legacy uncompiled regex baseline retained strictly for cProfile hotspot benchmarking."""
    if not proc_name or not isinstance(proc_name, str):
        return None
    name_lower = os.path.basename(proc_name.strip().lower())
    for bucket, tokens in WORKLOAD_BUCKETS.items():
        for token in tokens:
            pattern = rf"(^|[^a-z0-9]){re.escape(token)}([^a-z0-9]|$)"
            if re.search(pattern, name_lower):
                return bucket
    return None


def match_processes_batch_py(proc_names: list[str]) -> list[str | None]:
    """Pure-Python batch matcher over a list of process names."""
    return [match_process_to_bucket_py(n) for n in proc_names]


def is_protected_process_py(proc_name: str) -> bool:
    """Pure-Python reference implementation checking protected system processes."""
    if not proc_name or not isinstance(proc_name, str):
        return True

    raw_lower = proc_name.strip().lower()
    if not raw_lower:
        return True
    if raw_lower.startswith(("kworker", "rcu", "mt76")):
        return True

    name_lower = os.path.basename(raw_lower)
    if not name_lower:
        return True
    if name_lower.startswith(("kworker", "rcu", "mt76")):
        return True

    return bool(_COMPILED_PROTECTED_PATTERN.search(name_lower))


def match_process_to_bucket(proc_name: str) -> str | None:
    """Matches a process name to a workload bucket using Rust RegexSet (with pure-Python fallback)."""
    if not proc_name or not isinstance(proc_name, str):
        return None
    rk = get_rust_kernel()
    if rk is not None:
        return rk.match_process_to_bucket_rs(proc_name)
    return match_process_to_bucket_py(proc_name)


def match_processes_batch(proc_names: list[str]) -> list[str | None]:
    """Batch-matches process names using Rust RegexSet in a single FFI call (with pure-Python fallback)."""
    cleaned = [n if isinstance(n, str) else "" for n in proc_names]
    rk = get_rust_kernel()
    if rk is not None:
        return list(rk.match_processes_batch_rs(cleaned))
    return match_processes_batch_py(cleaned)


def is_protected_process(proc_name: str) -> bool:
    """Returns True if the process name belongs to the protected system process list."""
    if not proc_name or not isinstance(proc_name, str):
        return True
    rk = get_rust_kernel()
    if rk is not None:
        return bool(rk.is_protected_process_rs(proc_name))
    return is_protected_process_py(proc_name)


if __name__ == "__main__":
    assert match_process_to_bucket("gcc") == "COMPILATION"
    assert match_process_to_bucket("cc1plus") == "COMPILATION"
    assert match_process_to_bucket("chrome") == "BROWSING"
    assert match_process_to_bucket("google-chrome") == "BROWSING"
    assert match_process_to_bucket("code") == "CODING"
    assert match_process_to_bucket("bash") == "CODING"
    assert match_process_to_bucket("ffmpeg") == "MEDIA_PROCESSING"
    assert match_process_to_bucket("random_proc") is None
    assert is_protected_process("systemd") is True
    assert is_protected_process("gcc") is False
    assert is_protected_process("uninitialized") is False
    print("[✔] process_vocab tests passed successfully.")
