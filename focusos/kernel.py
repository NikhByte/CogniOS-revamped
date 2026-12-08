"""Runtime loader and pure-Python fallback toggle for the Rust PyO3 focusos_kernel extension."""

from __future__ import annotations

import contextlib
import os

try:
    if os.environ.get("FOCUSOS_FORCE_PYTHON_FALLBACK") == "1":
        raise ImportError("Pure-Python fallback forced via FOCUSOS_FORCE_PYTHON_FALLBACK=1")
    import focusos_kernel as _rust_kernel  # type: ignore[import-not-found]
    HAS_RUST_KERNEL: bool = True
except ImportError:
    _rust_kernel = None
    HAS_RUST_KERNEL = False

_USE_RUST_KERNEL: bool = HAS_RUST_KERNEL


def is_rust_kernel_active() -> bool:
    """Return True when the compiled Rust PyO3 extension is loaded and enabled."""
    return bool(_USE_RUST_KERNEL and _rust_kernel is not None)


def get_rust_kernel():
    """Return the underlying focusos_kernel extension module if active, else None."""
    return _rust_kernel if is_rust_kernel_active() else None


@contextlib.contextmanager
def force_python_fallback():
    """Context manager to temporarily force pure-Python fallback execution (e.g. in parity/fallback tests)."""
    global _USE_RUST_KERNEL
    prev = _USE_RUST_KERNEL
    _USE_RUST_KERNEL = False
    try:
        yield
    finally:
        _USE_RUST_KERNEL = prev
