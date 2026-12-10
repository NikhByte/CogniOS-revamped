#!/usr/bin/env bash
# CogniOS - Automated Environment Setup & Launcher
set -e

if [ "$(uname -s)" != "Linux" ]; then
    echo "CogniOS error: CogniOS supports Linux only; macOS and Windows are not supported." >&2
    exit 1
fi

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

# 2. Ensure the required focusos_kernel Rust extension matches current sources
RUST_CRATE_DIR="$SCRIPT_DIR/rust/focusos_kernel"
if [ -d "$RUST_CRATE_DIR" ]; then
    export PATH="$HOME/.cargo/bin:$PATH"
    NEEDS_RUST_BUILD=0
    if ! "$VENV_PYTHON" -c "import focusos_kernel" &>/dev/null; then
        NEEDS_RUST_BUILD=1
    else
        SO_PATH="$("$VENV_PYTHON" -c "import focusos_kernel; print(focusos_kernel.focusos_kernel.__file__)" 2>/dev/null || true)"
        if [ -n "$SO_PATH" ] && [ -n "$(find "$RUST_CRATE_DIR/src" "$RUST_CRATE_DIR/Cargo.toml" "$RUST_CRATE_DIR/Cargo.lock" -type f -newer "$SO_PATH" 2>/dev/null | head -n 1)" ]; then
            NEEDS_RUST_BUILD=1
        fi
    fi

    if [ "$NEEDS_RUST_BUILD" -eq 1 ]; then
        if ! command -v cargo &>/dev/null || ! command -v rustc &>/dev/null; then
            echo "CogniOS error: Rust cargo/rustc are required. Install the Rust toolchain and rerun ./start.sh." >&2
            exit 1
        fi
        echo "🦀 Building required focusos_kernel Rust extension..."
        "$VENV_PYTHON" -m pip install --upgrade 'maturin>=1.7,<2'
        VIRTUAL_ENV="$VENV_DIR" "$VENV_PYTHON" -m maturin develop --locked --release --manifest-path "$RUST_CRATE_DIR/Cargo.toml"
    fi
fi

PYTHONPATH="$SCRIPT_DIR" "$VENV_PYTHON" -c \
    'import focusos_kernel; from focusos.kernel import is_rust_kernel_active; assert is_rust_kernel_active()' || {
    echo "CogniOS error: required focusos_kernel Rust extension is unavailable or inactive." >&2
    exit 1
}

# 3. Run CogniOS main application using the virtual environment
exec "$VENV_PYTHON" "$SCRIPT_DIR/main.py" "$@"
