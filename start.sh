#!/usr/bin/env bash
# CogniOS - Automated Environment Setup & Launcher
set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

VENV_DIR="$SCRIPT_DIR/.venv"
VENV_PYTHON="$VENV_DIR/bin/python"

# 1. Create virtual environment if it doesn't exist
if [ ! -f "$VENV_PYTHON" ]; then
    echo "======================================================="
    echo "📦 Setting up isolated CogniOS environment (.venv)..."
    echo "======================================================="
    if command -v python3 &>/dev/null; then
        PYTHON_BIN="python3"
    elif command -v python &>/dev/null; then
        PYTHON_BIN="python"
    else
        echo "❌ Error: Python 3 is not installed or not in PATH."
        exit 1
    fi

    "$PYTHON_BIN" -m venv "$VENV_DIR"
    echo "✔ Created virtual environment at $VENV_DIR"
    
    echo "📥 Installing required dependencies from requirements.txt..."
    "$VENV_PYTHON" -m pip install --upgrade pip
    "$VENV_PYTHON" -m pip install -r "$SCRIPT_DIR/requirements.txt"
    echo "✔ Dependencies installed successfully!"
fi

# 2. Ensure focusos_kernel Rust extension matches current sources when build tools exist
RUST_CRATE_DIR="$SCRIPT_DIR/rust/focusos_kernel"
if [ -d "$RUST_CRATE_DIR" ]; then
    export PATH="$HOME/.cargo/bin:$PATH"
    MATURIN_BIN=""
    if [ -x "$VENV_DIR/bin/maturin" ]; then
        MATURIN_BIN="$VENV_DIR/bin/maturin"
    elif command -v maturin &>/dev/null; then
        MATURIN_BIN="$(command -v maturin)"
    fi

    NEEDS_RUST_BUILD=0
    if ! "$VENV_PYTHON" -c "import focusos_kernel" &>/dev/null; then
        NEEDS_RUST_BUILD=1
    else
        SO_PATH="$("$VENV_PYTHON" -c "import focusos_kernel; print(focusos_kernel.__file__)" 2>/dev/null || true)"
        if [ -n "$SO_PATH" ] && [ -n "$(find "$RUST_CRATE_DIR/src" "$RUST_CRATE_DIR/Cargo.toml" "$RUST_CRATE_DIR/Cargo.lock" -type f -newer "$SO_PATH" 2>/dev/null | head -n 1)" ]; then
            NEEDS_RUST_BUILD=1
        fi
    fi

    if [ "$NEEDS_RUST_BUILD" -eq 1 ]; then
        if [ -n "$MATURIN_BIN" ] && command -v cargo &>/dev/null; then
            echo "🦀 Building focusos_kernel Rust extension..."
            VIRTUAL_ENV="$VENV_DIR" "$MATURIN_BIN" develop --release --manifest-path "$RUST_CRATE_DIR/Cargo.toml"
        else
            echo "⚠️  Rust build tools (cargo/maturin) unavailable; continuing with pure-Python fallback."
        fi
    fi
fi

# 3. Run CogniOS main application using the virtual environment
exec "$VENV_PYTHON" "$SCRIPT_DIR/main.py" "$@"
