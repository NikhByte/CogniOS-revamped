"""Loader for the Rust PyO3 focusos_kernel extension (required on Linux)."""

from __future__ import annotations

import sys

FOCUSOS_KERNEL_API_VERSION = 4
_MANDATORY_RUST_SYMBOLS = (
    "RustLayer1Collector",
    "RustProcScanner",
    "RustKernelGuardrailEvaluator",
    "blackbox_analyze_metrics_rs",
)

try:
    import focusos_kernel as _rust_kernel  # type: ignore[import-not-found]

    actual_api_version = getattr(_rust_kernel, "FOCUSOS_KERNEL_API_VERSION", None)
    if actual_api_version != FOCUSOS_KERNEL_API_VERSION:
        raise ImportError(
            "Incompatible focusos_kernel API version: "
            f"expected {FOCUSOS_KERNEL_API_VERSION}, got {actual_api_version!r}"
        )
    missing_symbols = tuple(
        name for name in _MANDATORY_RUST_SYMBOLS if not hasattr(_rust_kernel, name)
    )
    if missing_symbols:
        raise ImportError(
            "Incompatible focusos_kernel module; missing mandatory symbols: "
            + ", ".join(missing_symbols)
        )
    HAS_RUST_KERNEL = True
except ImportError as exc:
    if sys.platform.startswith("linux"):
        raise RuntimeError(
            "The focusos_kernel Rust extension is required on Linux but could not be imported "
            "or is incompatible. Reinstall CogniOS with its native extension "
            "(bash install.sh --update)."
        ) from exc
    _rust_kernel = None
    HAS_RUST_KERNEL = False

_USE_RUST_KERNEL: bool = HAS_RUST_KERNEL


def is_rust_kernel_active() -> bool:
    """Return True when the compiled Rust PyO3 extension is loaded and enabled."""
    return bool(_USE_RUST_KERNEL and _rust_kernel is not None)


def get_rust_kernel():
    """Return the underlying focusos_kernel extension module if active, else None."""
    return _rust_kernel if is_rust_kernel_active() else None


def require_rust_kernel():
    """Return the loaded Rust extension; raise if it is unavailable (no Python fallback exists)."""
    if _rust_kernel is None:
        raise RuntimeError("The focusos_kernel Rust extension is required but not loaded.")
    return _rust_kernel
