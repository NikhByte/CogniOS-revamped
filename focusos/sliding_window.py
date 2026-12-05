import os
import sys
import sqlite3
import time
import pandas as pd
from collections import deque
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config import DB_PATH
from config import SLIDING_WIND_N
from utils.helpers import contiguous_suffix_start_index, to_utc_epoch

MAX_WINDOW_STALE_SEC = 15.0
MAX_SESSION_GAP_SEC = 5.0
#commenting some part of the sliding window file
#other modules will suffer because as buffer implementation will cause other modules to work on the stale 
# class SlidingWindowBuffer:
#     def __init__(self, maxlen: int = SLIDING_WIND_N):
#        # it initialises the deque with a maxlen=SLIDING_WIND_N
#         self.buffer = deque(maxlen=maxlen)

#     def add(self, snapshot: dict) -> None:
#         # this checks the deque  if full then drops the oldest adds newest
#         self.buffer.append(snapshot)

#     def is_ready(self) -> bool:
#         # keeps check if maxlen is achieved or not
#         return len(self.buffer) == self.buffer.maxlen

#     def get_window(self) -> list[dict]:
#         # Returns a copy of the current buffer as a standard Python list.
#         return list(self.buffer)
def get_window_from_db(
    db_path=DB_PATH,
    limit=SLIDING_WIND_N,
    max_stale_sec: float = MAX_WINDOW_STALE_SEC,
    max_gap_sec: float = MAX_SESSION_GAP_SEC,
    now=None,
):
    conn = None
    try:
        conn = sqlite3.connect(db_path, timeout=10.0)
        # Order by primary key insertion order (id DESC) rather than lexicographical timestamp
        query = "SELECT * FROM layer1_sys ORDER BY id DESC LIMIT ?"
        df = pd.read_sql_query(query, conn, params=(int(limit),))
        if df.empty:
            return None

        # Reverses the dataframe so the oldest data is first, newest is last
        df = df.iloc[::-1].reset_index(drop=True)

        if "timestamp" in df.columns:
            ref_now = time.time() if now is None else to_utc_epoch(now)
            epochs = [to_utc_epoch(ts) for ts in df["timestamp"]]
            latest_epoch = epochs[-1] if epochs else None
            if latest_epoch is None or ref_now is None or (ref_now - latest_epoch) > max_stale_sec:
                return None

            start_idx = contiguous_suffix_start_index(epochs, max_gap_sec=max_gap_sec)
            if start_idx >= len(df):
                return None
            if start_idx > 0:
                df = df.iloc[start_idx:].reset_index(drop=True)

        return df
    except Exception as e:
        print(f"Window Extraction Error: {e}")
        return None
    finally:
        if conn is not None:
            conn.close()
