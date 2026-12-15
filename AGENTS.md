# CogniOS-revamped agent rules

1. Work the lowest-numbered open issue labelled `lean-core`. Follow its Done-when list. One issue per PR.
2. Extend the existing crate `rust/focusos_kernel`; do not add Python twins of Rust functions. Keep `cargo test` at 0 warnings.
3. Keep `tests/test_code_health.py` invariants: no SQLite connections, network calls or model fits at import time, and every non-test module reachable from `ENTRYPOINTS`.
4. Do not report test results unless re-run after the final edit (`cargo test`, `maturin develop --release`, `pytest -q`).
5. Keep plans and notes out of the repository.
