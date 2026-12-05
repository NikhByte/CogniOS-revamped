"""Semantic workload bucket definitions and process matching rules."""

import os
import re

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


def _compile_word_boundary_pattern(tokens: set[str]) -> re.Pattern:
    """Compiles a word-boundary alternation regex sorted longest-token-first."""
    ordered = sorted((re.escape(tok) for tok in tokens), key=len, reverse=True)
    return re.compile(rf"(?:^|[^a-z0-9])(?:{'|'.join(ordered)})(?:[^a-z0-9]|$)")


_COMPILED_BUCKET_PATTERNS: dict[str, re.Pattern] = {
    bucket: _compile_word_boundary_pattern(tokens)
    for bucket, tokens in WORKLOAD_BUCKETS.items()
}

_COMPILED_PROTECTED_PATTERN: re.Pattern = _compile_word_boundary_pattern(PROTECTED_NAMES)


def match_process_to_bucket(proc_name: str) -> str | None:
    """Matches a process name to a workload bucket using pre-compiled word-boundary regexes."""
    if not proc_name or not isinstance(proc_name, str):
        return None

    name_lower = os.path.basename(proc_name.strip().lower())

    for bucket, pattern in _COMPILED_BUCKET_PATTERNS.items():
        if pattern.search(name_lower):
            return bucket

    return None


def is_protected_process(proc_name: str) -> bool:
    """Returns True if the process name belongs to the protected system process list."""
    if not proc_name or not isinstance(proc_name, str):
        return True

    name_lower = os.path.basename(proc_name.strip().lower())
    if name_lower.startswith(("kworker", "rcu", "mt76")):
        return True

    return bool(_COMPILED_PROTECTED_PATTERN.search(name_lower))


if __name__ == "__main__":
    assert match_process_to_bucket("gcc") == "COMPILATION"
    assert match_process_to_bucket("cc1plus") == "COMPILATION"
    assert match_process_to_bucket("chrome") == "BROWSING"
    assert match_process_to_bucket("google-chrome") == "BROWSING"
    assert match_process_to_bucket("code") == "CODING"
    assert match_process_to_bucket("bash") == "CODING"
    assert match_process_to_bucket("random_proc") is None
    assert is_protected_process("systemd") is True
    assert is_protected_process("gcc") is False
    assert is_protected_process("uninitialized") is False
    print("[✔] process_vocab tests passed successfully.")
