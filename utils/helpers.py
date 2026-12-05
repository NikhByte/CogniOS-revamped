from datetime import datetime, timezone
import math
from numbers import Real
import os
import re
import time
from typing import Iterable, Optional
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

_ISO_FRAC_RE = re.compile(
    r"^(\d{4}-\d{2}-\d{2}[T ]\d{2}:\d{2}:\d{2})(?:\.(\d+))?(Z|z|[+-]\d{2}:?\d{2})?$"
)


def parse_utc_timestamp(value) -> Optional[datetime]:
    """Normalize epoch numbers/strings, ISO-8601 strings, datetimes, and SQLite UTC strings to a UTC datetime."""
    if value is None or isinstance(value, bool):
        return None

    if isinstance(value, datetime):
        # Guard pandas NaT (subclass of datetime whose timestamp/year raises or is NaT)
        if value != value or type(value).__name__ == "NaTType":
            return None
        if value.tzinfo is None or value.tzinfo.utcoffset(value) is None:
            return value.replace(tzinfo=timezone.utc)
        return value.astimezone(timezone.utc)

    if isinstance(value, Real):
        f_val = float(value)
        if not math.isfinite(f_val):
            return None
        try:
            return datetime.fromtimestamp(f_val, tz=timezone.utc)
        except (OSError, OverflowError, ValueError):
            return None

    if not isinstance(value, str):
        return None

    ts_str = value.strip()
    if not ts_str:
        return None

    # Numeric Unix epoch strings (e.g. "1764236700" or "1764236700.123456")
    if ":" not in ts_str and not (len(ts_str) >= 10 and ts_str[4] == "-" and ts_str[7] == "-"):
        try:
            f_val = float(ts_str)
            if math.isfinite(f_val) and (f_val == 0.0 or abs(f_val) >= 1e8 or "." in ts_str):
                # Reject time-like or date-like tokens that aren't pure numbers (float() already rejects ":" / "-")
                return datetime.fromtimestamp(f_val, tz=timezone.utc)
        except (OSError, OverflowError, ValueError):
            pass

    # Normalize trailing Z/z for Python 3.10+ compatibility
    iso_candidate = ts_str[:-1] + "+00:00" if ts_str.endswith(("Z", "z")) else ts_str

    dt: Optional[datetime] = None
    try:
        # Reject time-only strings (must contain at least YYYY-MM-DD date prefix)
        if len(iso_candidate) >= 10 and iso_candidate[4] == "-" and iso_candidate[7] == "-":
            dt = datetime.fromisoformat(iso_candidate)
    except ValueError:
        dt = None

    if dt is None:
        match = _ISO_FRAC_RE.match(ts_str)
        if match:
            base, frac, tz_part = match.groups()
            micro = (frac or "").ljust(6, "0")[:6]
            tz_norm = ""
            if tz_part:
                if tz_part in ("Z", "z"):
                    tz_norm = "+00:00"
                elif len(tz_part) == 5 and ":" not in tz_part:
                    tz_norm = f"{tz_part[:3]}:{tz_part[3:]}"
                else:
                    tz_norm = tz_part
            rebuilt = f"{base.replace(' ', 'T')}.{micro}{tz_norm}"
            try:
                dt = datetime.fromisoformat(rebuilt)
            except ValueError:
                return None
        else:
            return None

    if dt.tzinfo is None or dt.tzinfo.utcoffset(dt) is None:
        return dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(timezone.utc)


def to_utc_epoch(value) -> Optional[float]:
    """Convert any supported timestamp representation to UTC Unix epoch seconds, or None if invalid."""
    if type(value) is str and len(value) >= 25 and value[4] == "-" and value[7] == "-" and value[-6] in ("+", "-"):
        try:
            dt_fast = datetime.fromisoformat(value)
            if dt_fast.tzinfo is not None:
                return dt_fast.timestamp()
        except ValueError:
            pass
    dt = parse_utc_timestamp(value)
    return dt.timestamp() if dt is not None else None


def format_utc_iso(dt: Optional[datetime] = None) -> str:
    """Format a datetime (default: current UTC time) as ISO-8601 in UTC with fixed 6-digit microseconds."""
    if dt is None:
        target = datetime.now(timezone.utc)
    elif dt.tzinfo is None or dt.tzinfo.utcoffset(dt) is None:
        target = dt.replace(tzinfo=timezone.utc)
    else:
        target = dt.astimezone(timezone.utc)
    return target.isoformat(timespec="microseconds")


def format_local_hms(value, tz=None) -> Optional[str]:
    """Convert any supported timestamp into local HH:MM:SS, honoring explicit tz or TZ environment variable."""
    dt_utc = parse_utc_timestamp(value)
    if dt_utc is None:
        return None

    if tz is not None:
        target_tz = ZoneInfo(tz) if isinstance(tz, str) else tz
        return dt_utc.astimezone(target_tz).strftime("%H:%M:%S")

    tz_env = os.environ.get("TZ")
    if tz_env:
        tz_name = tz_env.lstrip(":").strip()
        if tz_name:
            try:
                return dt_utc.astimezone(ZoneInfo(tz_name)).strftime("%H:%M:%S")
            except (ZoneInfoNotFoundError, KeyError, ValueError):
                if hasattr(time, "tzset"):
                    time.tzset()
                return time.strftime("%H:%M:%S", time.localtime(dt_utc.timestamp()))

    return dt_utc.astimezone().strftime("%H:%M:%S")


def contiguous_suffix_start_index(epochs: Iterable[Optional[float]], max_gap_sec: float = 5.0) -> int:
    """
    Given a chronological sequence of UTC epoch values, return the start index of the
    contiguous suffix ending at the last element where every adjacent delta is in [0, max_gap_sec].
    Returns len(seq) if the sequence is empty or the latest timestamp is invalid.
    """
    seq = list(epochs)
    n = len(seq)
    if n == 0:
        return 0

    last = seq[-1]
    if last is None or not math.isfinite(last):
        return n

    start_idx = 0
    for i in range(n - 1, 0, -1):
        curr = seq[i]
        prev = seq[i - 1]
        if curr is None or prev is None or not math.isfinite(curr) or not math.isfinite(prev):
            start_idx = i
            break
        gap = curr - prev
        if gap < 0.0 or gap > max_gap_sec:
            start_idx = i
            break
    return start_idx


def rate_mb_s(current_bytes, last_bytes, elapsed_sec):

    if last_bytes is None or elapsed_sec <= 0:
        return None
    # how many bytes have been sent/received since the last check, and convert to MB/s by dividing by 1 MB
    delta_bytes = current_bytes - last_bytes
    return (delta_bytes / elapsed_sec) / (1024 * 1024)
      
def rate_per_second(current, previous, elapsed_time):
    if previous is None or elapsed_time <= 0:
        return None

    return (current - previous) / elapsed_time