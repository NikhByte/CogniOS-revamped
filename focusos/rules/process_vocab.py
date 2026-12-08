"""Semantic workload bucket definitions and process matching rules (Rust PyO3 RegexSet + pure-Python fallback)."""

from __future__ import annotations

import json
import os
import re

from focusos.kernel import get_rust_kernel

_VOCAB_JSON_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "process_vocab.json")
with open(_VOCAB_JSON_PATH, "r", encoding="utf-8") as _vf:
    _VOCAB_DATA = json.load(_vf)

ALL_WORKLOAD_CLASSES = tuple(_VOCAB_DATA["all_workload_classes"])

WORKLOAD_BUCKETS = {
    bucket: set(tokens)
    for bucket, tokens in _VOCAB_DATA["buckets"].items()
}

# Critical system/session processes that must NEVER be modified by optimization
PROTECTED_NAMES = set(_VOCAB_DATA["protected"])
PROTECTED_PREFIXES = tuple(_VOCAB_DATA["protected_prefixes"])
NON_BUCKET_BINARIES = tuple(_VOCAB_DATA["non_bucket_binaries"])
FEATURE_TOKENS = _VOCAB_DATA["feature_tokens"]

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


def _is_dynamic_linker_or_excluded(name_lower: str) -> bool:
    if any(name_lower.startswith(prefix) for prefix in NON_BUCKET_BINARIES):
        return True
    if name_lower.startswith("ld-") and ".so" in name_lower:
        return True
    return False


def match_process_to_bucket_py(proc_name: str) -> str | None:
    """Pure-Python reference implementation of delimited token / word-boundary matching."""
    if not proc_name or not isinstance(proc_name, str):
        return None

    name_lower = os.path.basename(proc_name.strip().lower())
    if not name_lower or _is_dynamic_linker_or_excluded(name_lower):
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
    if raw_lower.startswith(PROTECTED_PREFIXES):
        return True

    name_lower = os.path.basename(raw_lower)
    if not name_lower:
        return True
    if name_lower.startswith(PROTECTED_PREFIXES):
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
