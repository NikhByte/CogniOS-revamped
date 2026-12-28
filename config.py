import os
from dotenv import load_dotenv

load_dotenv()

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DB_PATH = os.path.join(BASE_DIR, "cognios_telemetry.db")
AUTO_REFRESH = 5  # seconds between dashboard refreshes (allowed 2-30)
AUTO_REFRESH_MIN = 2
AUTO_REFRESH_MAX = 30
TELEMETRY_RETENTION_SEC = 86400  # 24-hour rolling retention for layer1_sys and layer2_proc
TELEMETRY_PRUNE_INTERVAL_SEC = 60  # Run telemetry retention cleanup once every 60 seconds

# OS Doctor Config
# All paths are absolute (built from BASE_DIR) so they do not depend on the
# folder you run a script from. The daemon writes ONE database file: alerts,
# diagnoses, BlackBox heartbeat and telemetry are all tables of DB_PATH.
# The old per-feature files are only read once to import their rows.
OS_DOCTOR_DB_PATH = DB_PATH
ALERTS_DB_PATH = DB_PATH
LEGACY_ALERTS_DB_PATH = os.path.join(BASE_DIR, "os_doctor", "alerts.db")
ALERTS_TABLE_NAME = "alerts"

# OS Doctor detector: PSI/kernel rules plus a baseline learned on this host
OS_DOCTOR_GUARDRAIL_PERSISTENCE_TICKS = 3  # consecutive checks (15 s) before a rule alerts
OS_DOCTOR_BASELINE_CAPACITY = 1440         # 2 h of 5 s samples
OS_DOCTOR_BASELINE_MIN_SAMPLES = 720       # 1 h of learning before learned deviations can alert
OS_DOCTOR_Z_THRESHOLD = 6.0
OS_DOCTOR_Z_PERSISTENCE_CHECKS = 3
OS_DOCTOR_BASELINE_PATH = os.path.join(BASE_DIR, "os_doctor", "baseline.json")
OS_DOCTOR_GUARDRAIL_DVFS_THERMAL_COOLDOWN = 3
OS_DOCTOR_GAUGE_MAX_AGE_SEC = 300  # dashboard gauge ignores alerts older than this
OS_DOCTOR_INCIDENT_GAP_SEC = 60  # same trigger again within this gap updates the open alert instead of adding one

# FocusOS Rule Engine Config
# FocusOS pressure detector (focusos/pressure.py)
FOCUS_PSI_ON = 25.0        # cpu_psi_some_avg10 at or above this = stressed ...
FOCUS_ON_SEC = 10.0        # ... for this long
FOCUS_PSI_OFF = 10.0       # below this = calm again ...
FOCUS_OFF_SEC = 30.0       # ... for this long
FOCUS_PROTECT_FOCUSED = True  # never throttle the focused window's app (needs the GNOME extension, see README)
FOCUS_MODE = "act"         # "act" = throttle hogs; "watch" = only log what it would do
FOCUS_BG_WEIGHT = 20       # CPUWeight given to a throttled unit (normal is 100)
FOCUS_BG_IO_WEIGHT = 20
FOCUS_THROTTLE_STATE_PATH = ""  # empty = ~/.local/state/cognios/throttled.json
FOCUS_MAX_THROTTLED = 3    # at most this many units are throttled at once
FOCUS_REEVAL_SEC = 5.0     # while stressed, look for new culprits this often
FOCUS_RELEASE_SEC = 30.0   # a throttled unit below half of FOCUS_MIN_CPU_PCT this long is restored
# Never throttled. Matched as whole words (case-insensitive) against the unit name and the
# process names inside it. Editable on the dashboard Config page.
FOCUS_PROTECT_PATTERNS = [
    # desktop, audio and interactive apps
    "gnome-shell", "org.gnome.Shell", "pipewire", "wireplumber", "pulseaudio", "Xwayland",
    "gnome-terminal", "org.gnome.Terminal", "ptyxis", "kitty", "alacritty", "code", "antigravity",
    "cursor", "firefox", "chrome", "chromium", "brave", "zoom", "teams", "obs",
    "cognios", "streamlit",
    # your own builds: a terminal tab running these is foreground work, not a background hog
    "cargo", "rustc", "make", "ninja", "cmake", "gcc", "cc1", "cc1plus", "clang", "ld", "mold",
]
FOCUS_MIN_CPU_PCT = 50.0   # a cgroup must average this CPU% (of one core) to be named a culprit
FOCUS_IO_PSI_ON = 30.0     # io_psi_some_avg10 at or above this (for FOCUS_ON_SEC) also = stressed
FOCUS_IO_PSI_OFF = 10.0    # disk is calm again below this
FOCUS_MIN_IO_MBPS = 20.0   # ... or this much disk read+write (MB/s) makes a cgroup a culprit
FOCUS_MEM_PSI_ON = 20.0    # memory_psi_some_avg10 at or above this (for FOCUS_ON_SEC) also = stressed
FOCUS_MEM_PSI_OFF = 5.0    # memory is calm again below this
FOCUS_MIN_MEM_MB = 1024.0  # ... and a cgroup using this much memory (MB) is a culprit under memory pressure
FOCUS_MEM_CAP = True       # under memory pressure, stop memory hogs from growing (MemoryHigh at their current size)
FOCUS_MEM_CAP_FLOOR_MB = 256.0  # never cap a unit below this

# Blackbox config

DEFAULT_GROQ_MODEL = "llama-3.3-70b-versatile"
_DEPRECATED_GROQ_MODELS = frozenset({"qwen/qwen3.8-27b"})

def _normalize_groq_model(model_value) -> str:
    cleaned = str(model_value or "").strip()
    if not cleaned or cleaned in _DEPRECATED_GROQ_MODELS:
        return DEFAULT_GROQ_MODEL
    return cleaned

GROQ_API_KEY = os.getenv("GROQ_API_KEY", "")
GROQ_MODEL = _normalize_groq_model(os.getenv("GROQ_MODEL", DEFAULT_GROQ_MODEL))
BLACKBOX_DB_PATH = DB_PATH
BLACKBOX_WINDOW_SEC = 1800  # 30 minutes
BLACKBOX_CRASH_GAP_SEC = 30   # SIGKILL-only fallback, not the primary check

BLACKBOX_Z_THRESHOLD     = 2.8    # std deviations for spike
BLACKBOX_SLOPE_THRESHOLD = 0.003  # %/sec rise = suspicious
BLACKBOX_SUSTAINED_SEC   = 30     # spike must last this long
BLACKBOX_SUSTAINED_RATIO = 0.6    # 60% readings above threshold
BLACKBOX_TREND_WINDOW    = 600    # 10 min for slope calculation

# Alert / Telemetry thresholds
BLACKBOX_CPU_CRITICAL  = 90.0 # critical CPU usage threshold
BLACKBOX_MEM_CRITICAL  = 90.0 # critical memory usage threshold
BLACKBOX_ZOMBIE_LIMIT  = 10   # limit for zombie processes
BLACKBOX_TEMP_CRITICAL = 85.0 # critical temperature threshold
BLACKBOX_SWAP_CRITICAL = 80.0 # critical swap usage threshold

ANOMALY_CHECK_INTERVAL_SEC = 5    # OS Doctor check cadence (one baseline sample per check)
OS_DOCTOR_L1_WINDOW = 30          # ~30s contiguous L1 rows required to leave cold start
OS_DOCTOR_L2_WINDOW = 6           # ~30s contiguous L2 (5s) rows required to leave cold start

# User-editable configuration overrides from dashboard UI
CONFIG_OVERRIDES_PATH = os.path.join(BASE_DIR, "config_overrides.json")

_ANCHORED_PATH_KEYS = ("BLACKBOX_DB_PATH", "DB_PATH", "OS_DOCTOR_DB_PATH", "ALERTS_DB_PATH")

def _normalize_override_value(key: str, val):
    if key in _ANCHORED_PATH_KEYS and isinstance(val, str) and val and not os.path.isabs(val):
        return os.path.join(BASE_DIR, val)
    return val

_LAST_OVERRIDES_MTIME: float | None = None

def _invalidate_dashboard_caches() -> None:
    import sys

    dp_mod = sys.modules.get("dashboard.data_provider")
    if dp_mod is not None and hasattr(dp_mod, "clear_dashboard_caches"):
        try:
            dp_mod.clear_dashboard_caches()
        except Exception:
            pass

def _apply_override_mapping(overrides: dict) -> dict:
    """Normalize override entries, update module globals, sync env vars, and clear caches."""
    import sys

    cfg_mod = sys.modules.get(__name__)
    normalized = {}
    for k, v in overrides.items():
        if k == "GROQ_MODEL":
            v = _normalize_groq_model(v)
        norm_val = _normalize_override_value(k, v)
        normalized[k] = norm_val
        globals()[k] = norm_val
        if cfg_mod is not None and k != "__name__":
            setattr(cfg_mod, k, norm_val)

    if "GROQ_MODEL" in normalized:
        model_val = str(normalized["GROQ_MODEL"]).strip()
        if model_val:
            os.environ["GROQ_MODEL"] = model_val
    if "GROQ_API_KEY" in normalized:
        key_val = str(normalized["GROQ_API_KEY"]).strip()
        if key_val:
            os.environ["GROQ_API_KEY"] = key_val

    _invalidate_dashboard_caches()
    return normalized

def load_config_overrides():
    global _LAST_OVERRIDES_MTIME
    if os.path.exists(CONFIG_OVERRIDES_PATH):
        try:
            _LAST_OVERRIDES_MTIME = os.path.getmtime(CONFIG_OVERRIDES_PATH)
            import json
            with open(CONFIG_OVERRIDES_PATH, "r") as f:
                overrides = json.load(f)
            if isinstance(overrides, dict):
                _apply_override_mapping(overrides)
        except Exception:
            pass

def reload_config_overrides_if_changed() -> bool:
    """Reload config_overrides.json if modified since last load."""
    try:
        if not os.path.exists(CONFIG_OVERRIDES_PATH):
            return False
        mtime = os.path.getmtime(CONFIG_OVERRIDES_PATH)
        if _LAST_OVERRIDES_MTIME is None or mtime > _LAST_OVERRIDES_MTIME:
            load_config_overrides()
            return True
    except Exception:
        pass
    return False

def save_config_overrides(updates: dict):
    """Saves user config changes from UI to config_overrides.json and updates current module globals."""
    global _LAST_OVERRIDES_MTIME
    import json

    updates = dict(updates)
    if "GROQ_MODEL" in updates:
        updates["GROQ_MODEL"] = _normalize_groq_model(updates["GROQ_MODEL"])
    existing = {}
    if os.path.exists(CONFIG_OVERRIDES_PATH):
        try:
            with open(CONFIG_OVERRIDES_PATH, "r") as f:
                existing = json.load(f)
        except Exception:
            pass
    normalized_updates = {k: _normalize_override_value(k, v) for k, v in updates.items()}
    existing.update(normalized_updates)
    with open(CONFIG_OVERRIDES_PATH, "w") as f:
        json.dump(existing, f, indent=2)

    try:
        _LAST_OVERRIDES_MTIME = os.path.getmtime(CONFIG_OVERRIDES_PATH)
    except OSError:
        pass
    _apply_override_mapping(normalized_updates)

# Load overrides on initial module import
load_config_overrides()

