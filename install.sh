#!/usr/bin/env bash
# CogniOS installer. Run as your own user (no root needed):
#   ./install.sh                 set up .venv, build the Rust kernel, install and start the user service
#   ./install.sh --ai            same, plus the optional AI packages (groq, google-genai)
#   ./install.sh --gnome-extension   same, plus the GNOME Shell extension that tells FocusOS
#                                which window has focus (log out and back in once to load it)
#   ./install.sh --check         check that FocusOS can work here (throttles and restores a test unit)
#   ./install.sh --uninstall     stop and remove the service and undo any CPU throttling
#   ./install.sh --uninstall --purge   also delete the local databases and state
set -euo pipefail

say() { printf 'CogniOS: %s\n' "$*"; }
warn() { printf 'CogniOS warning: %s\n' "$*" >&2; }
die() { printf 'CogniOS error: %s\n' "$*" >&2; exit 1; }

[[ "$(uname -s)" == "Linux" ]] || die "CogniOS supports Linux only; macOS and Windows are not supported."
(( EUID != 0 )) || die "Run this as your normal user, not as root."

MODE=install
PURGE=false
WITH_AI=false
WITH_GNOME_EXT=false
for arg in "$@"; do
    case "$arg" in
        --uninstall) MODE=uninstall ;;
        --purge) PURGE=true ;;
        --ai) WITH_AI=true ;;
        --gnome-extension) WITH_GNOME_EXT=true ;;
        --check) MODE=check ;;
        *) die "Usage: install.sh [--ai] [--gnome-extension] | --check | --uninstall [--purge]" ;;
    esac
done
[[ "$PURGE" == false || "$MODE" == uninstall ]] || die "--purge only works together with --uninstall."

REPO_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
VENV_DIR="$REPO_DIR/.venv"
VENV_PYTHON="$VENV_DIR/bin/python"
UNIT_DIR="${XDG_CONFIG_HOME:-$HOME/.config}/systemd/user"
UNIT_FILE="$UNIT_DIR/cognios.service"
STATE_DIR="${XDG_STATE_HOME:-$HOME/.local/state}/cognios"
EXT_UUID="cognios-focus@cognios.local"
EXT_DIR="${XDG_DATA_HOME:-$HOME/.local/share}/gnome-shell/extensions/$EXT_UUID"

install_gnome_extension() {
    command -v gnome-extensions >/dev/null 2>&1 || { warn "gnome-extensions not found; skipping the GNOME extension (FocusOS still uses the protect list)."; return 0; }
    mkdir -p "$EXT_DIR"
    cp -- "$REPO_DIR/extras/gnome-extension/$EXT_UUID/metadata.json" "$REPO_DIR/extras/gnome-extension/$EXT_UUID/extension.js" "$EXT_DIR/"
    gnome-extensions enable "$EXT_UUID" 2>/dev/null ||
        say "GNOME extension copied. Log out and back in, then run: gnome-extensions enable $EXT_UUID"
    say "GNOME focus extension installed (takes effect after your next login on Wayland)."
}
KERNEL_CHECK='import focusos_kernel; from focusos.kernel import is_rust_kernel_active; assert is_rust_kernel_active()'

have_user_systemd() { systemctl --user show-environment >/dev/null 2>&1; }

uninstall() {
    if have_user_systemd; then
        systemctl --user disable --now cognios.service 2>/dev/null || true
    fi
    pkill -u "$(id -u)" -f '[c]ognios_as_daemon.py' 2>/dev/null || true
    if [[ -x "$VENV_PYTHON" ]]; then
        PYTHONPATH="$REPO_DIR" "$VENV_PYTHON" -m focusos.cgroup_actuator --restore-all || warn "Could not run the throttle restore."
    fi
    rm -f -- "$UNIT_FILE"
    if [[ -d "$EXT_DIR" ]]; then
        command -v gnome-extensions >/dev/null 2>&1 && gnome-extensions disable "$EXT_UUID" 2>/dev/null || true
        rm -rf -- "$EXT_DIR"
    fi
    have_user_systemd && systemctl --user daemon-reload || true
    if [[ "$PURGE" == true ]]; then
        rm -f -- "$REPO_DIR"/cognios_telemetry.db* "$REPO_DIR"/os_doctor.db* "$REPO_DIR"/os_doctor/alerts.db* \
                 "$REPO_DIR"/os_doctor/baseline.json "$REPO_DIR"/blackbox/blackbox.db*
        rm -rf -- "$STATE_DIR"
        say "Removed local databases and state."
    fi
    say "CogniOS service removed."
}

if [[ "$MODE" == uninstall ]]; then
    uninstall
    exit 0
fi

if [[ "$MODE" == check ]]; then
    [[ -x "$VENV_PYTHON" ]] || die "Run ./install.sh first."
    PYTHONPATH="$REPO_DIR" exec "$VENV_PYTHON" -m focusos.selfcheck --try
fi

command -v python3 >/dev/null 2>&1 || die "python3 is required."
command -v cargo >/dev/null 2>&1 && command -v rustc >/dev/null 2>&1 ||
    die "Rust cargo/rustc are required. Install the Rust toolchain (https://rustup.rs) and rerun ./install.sh."

if command -v uv >/dev/null 2>&1; then
    # Same locked versions as CI (uv.lock).
    say "Installing Python dependencies from uv.lock..."
    UV_EXTRAS=()
    [[ "$WITH_AI" == true ]] && UV_EXTRAS=(--extra ai)
    (cd "$REPO_DIR" && uv sync --frozen --quiet "${UV_EXTRAS[@]}") || die "uv sync --frozen failed."
    uv pip install --quiet --python "$VENV_PYTHON" 'maturin>=1.7,<2' || die "Could not install maturin."
else
    warn "uv not found; installing with pip (versions are not locked). Install uv for the tested versions: https://docs.astral.sh/uv/"
    if [[ ! -x "$VENV_PYTHON" ]]; then
        say "Creating virtual environment (.venv)..."
        python3 -m venv "$VENV_DIR" || die "Could not create .venv (on Debian/Ubuntu install the python3-venv package)."
    fi
    say "Installing Python dependencies..."
    "$VENV_PYTHON" -m pip install --quiet --upgrade pip
    "$VENV_PYTHON" -m pip install --quiet -r "$REPO_DIR/requirements.txt" 'maturin>=1.7,<2'
    if [[ "$WITH_AI" == true ]]; then
        "$VENV_PYTHON" -m pip install --quiet 'groq>=1.6.0' 'google-genai>=2.16.0'
    fi
fi

say "Building the Rust kernel (first build takes a few minutes)..."
VIRTUAL_ENV="$VENV_DIR" "$VENV_PYTHON" -m maturin develop --locked --release \
    --manifest-path "$REPO_DIR/rust/focusos_kernel/Cargo.toml" ||
    die "Failed to build the required focusos_kernel Rust extension."
PYTHONPATH="$REPO_DIR" "$VENV_PYTHON" -c "$KERNEL_CHECK" ||
    die "focusos_kernel built but is not active."

have_user_systemd || die "No systemd user session found. Log in through a normal desktop session and rerun."

mkdir -p "$UNIT_DIR"
cat > "$UNIT_FILE" <<SERVICE
[Unit]
Description=CogniOS telemetry daemon

[Service]
Type=simple
WorkingDirectory=$REPO_DIR
Environment=PYTHONPATH=$REPO_DIR
ExecStart=$VENV_PYTHON $REPO_DIR/cognios_as_daemon.py
ExecStopPost=$VENV_PYTHON -m focusos.cgroup_actuator --restore-all
Restart=on-failure
RestartSec=3
NoNewPrivileges=true

[Install]
WantedBy=default.target
SERVICE

systemctl --user daemon-reload
systemctl --user enable --now cognios.service
# Keep the service running after logout and start it at boot (best effort).
loginctl enable-linger "$USER" 2>/dev/null || warn "Could not enable lingering; the service will stop when you log out."

[[ "$WITH_GNOME_EXT" == true ]] && install_gnome_extension

say "Installed. Status: systemctl --user status cognios.service"
say "Dashboard: ./start.sh"
