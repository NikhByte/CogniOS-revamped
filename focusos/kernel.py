"""Loader for the Rust PyO3 focusos_kernel extension. CogniOS is Linux-only and always needs it."""

from __future__ import annotations

FOCUSOS_KERNEL_API_VERSION = 4
_MANDATORY_RUST_SYMBOLS = (
    "RustLayer1Collector",
    "RustProcScanner",
    "RustKernelGuardrailEvaluator",
    "blackbox_analyze_metrics_rs",
    "engineer_os_doctor_sys_rs",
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
except ImportError as exc:
    raise RuntimeError(
        "The focusos_kernel Rust extension is required but could not be imported "
        "or is incompatible. Reinstall CogniOS with its native extension "
        "(./install.sh)."
    ) from exc


def is_rust_kernel_active() -> bool:
    """Always True once this module has imported (it raises otherwise)."""
    return True


def get_rust_kernel():
    """Return the loaded focusos_kernel extension module."""
    return _rust_kernel


def require_rust_kernel():
    """Return the loaded focusos_kernel extension module."""
    return _rust_kernel
