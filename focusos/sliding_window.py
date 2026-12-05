import os
import sys
import sqlite3
import pandas as pd

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config import DB_PATH, SLIDING_WIND_N


def get_window_from_db(db_path=DB_PATH, limit=SLIDING_WIND_N):
    conn = None
    try:
        conn = sqlite3.connect(db_path, timeout=10.0)
        query = "SELECT * FROM layer1_sys ORDER BY rowid DESC LIMIT ?"
        df = pd.read_sql_query(query, conn, params=(int(limit),))
        if df.empty:
            return None

        # Reverse so oldest snapshot is first and newest snapshot is last
        return df.iloc[::-1].reset_index(drop=True)
    except Exception as e:
        print(f"Window Extraction Error: {e}")
        return None
    finally:
        if conn is not None:
            conn.close()
