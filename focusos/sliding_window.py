import atexit
import os
import sqlite3
import sys
import threading
import time

import numpy as np
import pandas as pd

try:
    from pandas._libs.internals import BlockPlacement as _BlockPlacement
    from pandas.core.internals import BlockManager as _BlockManager
    from pandas.core.internals.blocks import new_block_2d as _new_block_2d
    _HAS_FAST_BLOCK_MGR = True
except Exception:
    _HAS_FAST_BLOCK_MGR = False

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config import DB_PATH, SLIDING_WIND_N
from utils.helpers import contiguous_suffix_start_index, to_utc_epoch

MAX_WINDOW_STALE_SEC = 15.0
MAX_SESSION_GAP_SEC = 5.0

_TLS = threading.local()
_ALL_CONNS_LOCK = threading.Lock()
_ALL_CONNS: set[sqlite3.Connection] = set()
_LAYOUT_CACHE: dict[tuple[str, ...], tuple] = {}
_STRING_COL_NAMES = frozenset({"timestamp", "process_data"})


def _rows_to_dataframe_fast(rows: list[tuple], columns: list[str]) -> pd.DataFrame:
    """Construct a DataFrame from SQLite tuples in ~0.17ms using consolidated typed blocks."""
    if not _HAS_FAST_BLOCK_MGR:
        return pd.DataFrame.from_records(rows, columns=columns)

    try:
        cols_key = tuple(columns)
        layout = _LAYOUT_CACHE.get(cols_key)
        if layout is None:
            col_index = pd.Index(columns)
            id_positions = [i for i, c in enumerate(columns) if c == "id"]
            str_positions = [i for i, c in enumerate(columns) if c in _STRING_COL_NAMES]
            excluded = set(id_positions) | set(str_positions)
            num_positions = [i for i in range(len(columns)) if i not in excluded]
            layout = (
                col_index,
                id_positions,
                _BlockPlacement(np.asarray(id_positions, dtype=np.intp)) if id_positions else None,
                str_positions,
                _BlockPlacement(np.asarray(str_positions, dtype=np.intp)) if str_positions else None,
                num_positions,
                _BlockPlacement(np.asarray(num_positions, dtype=np.intp)) if num_positions else None,
            )
            if len(_LAYOUT_CACHE) < 16:
                _LAYOUT_CACHE[cols_key] = layout

        col_index, id_pos, p_id, str_pos, p_str, num_pos, p_num = layout
        n_rows = len(rows)
        col_lists = list(zip(*rows))
        blocks = []
        if p_id is not None:
            id_arr = np.asarray([col_lists[i] for i in id_pos], dtype=np.int64)
            blocks.append(_new_block_2d(id_arr, placement=p_id))
        if p_str is not None:
            str_arr = np.empty((len(str_pos), n_rows), dtype=object)
            for out_i, src_i in enumerate(str_pos):
                str_arr[out_i] = col_lists[src_i]
            blocks.append(_new_block_2d(str_arr, placement=p_str))
        if p_num is not None:
            num_arr = np.asarray([col_lists[i] for i in num_pos], dtype=np.float64)
            blocks.append(_new_block_2d(num_arr, placement=p_num))

        mgr = _BlockManager(tuple(blocks), [col_index, pd.RangeIndex(n_rows)])
        return pd.DataFrame._from_mgr(mgr, axes=mgr.axes)
    except Exception:
        return pd.DataFrame.from_records(rows, columns=columns)


def close_cached_read_connections() -> None:
    """Close all cached thread-local SQLite read connections cleanly."""
    cache: dict | None = getattr(_TLS, "conn_cache", None)
    if cache is not None:
        cache.clear()
    with _ALL_CONNS_LOCK:
        conns = list(_ALL_CONNS)
        _ALL_CONNS.clear()
    for c in conns:
        try:
            c.close()
        except Exception:
            pass


atexit.register(close_cached_read_connections)


def get_cached_read_connection(db_path: str) -> sqlite3.Connection:
    """Return a thread-local SQLite connection keyed by (path, dev, ino) with bounded cache."""
    cache: dict = getattr(_TLS, "conn_cache", None)
    if cache is None:
        cache = {}
        _TLS.conn_cache = cache

    abs_path = os.path.abspath(db_path)
    try:
        st = os.stat(abs_path)
        key = (abs_path, st.st_dev, st.st_ino)
    except OSError:
        key = (abs_path, 0, 0)

    conn = cache.get(key)
    if conn is not None:
        return conn

    # Evict stale entries for the same path or if cache exceeds 4 handles
    stale_keys = [k for k in cache if k[0] == abs_path]
    for sk in stale_keys:
        old = cache.pop(sk)
        with _ALL_CONNS_LOCK:
            _ALL_CONNS.discard(old)
        try:
            old.close()
        except Exception:
            pass
    while len(cache) >= 4:
        oldest_key = next(iter(cache))
        old = cache.pop(oldest_key)
        with _ALL_CONNS_LOCK:
            _ALL_CONNS.discard(old)
        try:
            old.close()
        except Exception:
            pass

    conn = sqlite3.connect(abs_path, timeout=10.0)
    cache[key] = conn
    with _ALL_CONNS_LOCK:
        _ALL_CONNS.add(conn)
    return conn


def get_window_from_db(
    db_path=DB_PATH,
    limit=SLIDING_WIND_N,
    max_stale_sec: float = MAX_WINDOW_STALE_SEC,
    max_gap_sec: float = MAX_SESSION_GAP_SEC,
    now=None,
):
    """Fetch the latest contiguous, non-stale `limit` rows from `layer1_sys` in insertion order."""
    try:
        conn = get_cached_read_connection(db_path)
        cursor = conn.cursor()
        try:
            cursor.execute(
                "SELECT * FROM layer1_sys ORDER BY id DESC LIMIT ?",
                (int(limit),),
            )
        except sqlite3.OperationalError:
            cursor.execute(
                "SELECT * FROM layer1_sys ORDER BY rowid DESC LIMIT ?",
                (int(limit),),
            )
        rows = cursor.fetchall()
        if not rows:
            return None

        columns = [desc[0] for desc in cursor.description]
        rows.reverse()

        parsed_epochs = None
        if "timestamp" in columns:
            ts_idx = columns.index("timestamp")
            ref_now = time.time() if now is None else to_utc_epoch(now)
            epochs = [to_utc_epoch(r[ts_idx]) for r in rows]
            latest_epoch = epochs[-1] if epochs else None
            if (
                latest_epoch is None
                or ref_now is None
                or (max_stale_sec is not None and (ref_now - latest_epoch) > max_stale_sec)
            ):
                return None

            start_idx = contiguous_suffix_start_index(epochs, max_gap_sec=max_gap_sec)
            if start_idx >= len(rows):
                return None
            if start_idx > 0:
                rows = rows[start_idx:]
                epochs = epochs[start_idx:]
            parsed_epochs = epochs

        df = _rows_to_dataframe_fast(rows, columns)
        if parsed_epochs is not None:
            df.attrs["_utc_epochs"] = parsed_epochs
        return df
    except Exception as e:
        print(f"Window Extraction Error: {e}")
        return None
