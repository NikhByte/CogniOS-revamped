"""Shared pytest configuration."""

import os
import tempfile

import pytest

# Tests never write into the real logs/ folder.
os.environ.setdefault("COGNIOS_LOG_DIR", tempfile.mkdtemp(prefix="cognios-test-logs-"))


def pytest_collection_modifyitems(config, items):
    """Timing-budget tests (marked `perf`) only run when COGNIOS_PERF_TESTS=1."""
    if os.environ.get("COGNIOS_PERF_TESTS") == "1":
        return
    skip_perf = pytest.mark.skip(reason="timing budget; set COGNIOS_PERF_TESTS=1 to run")
    for item in items:
        if "perf" in item.keywords:
            item.add_marker(skip_perf)
