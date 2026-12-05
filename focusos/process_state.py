"""Process State Registry for tracking original process scheduling parameters and performing rollbacks."""

import json
import sqlite3
import time
import psutil

try:
    import config
    from config import DB_PATH
except ImportError:
    import os
    import sys
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    import config
    from config import DB_PATH
import os

# Global in-memory cache: pid -> original state dict
_registry = {}
_loaded_db_path: str | None = None


def _resolve_db_path(db_path: str | None = None) -> str:
    target = db_path if db_path is not None else getattr(config, "DB_PATH", DB_PATH)
    return os.path.abspath(str(target))


def _init_db(db_path: str | None = None):
    """Initializes the process_state_registry table for crash-resilient rollback tracking."""
    target_db = _resolve_db_path(db_path)
    try:
        parent = os.path.dirname(target_db)
        if parent:
            os.makedirs(parent, exist_ok=True)
        conn = sqlite3.connect(target_db, timeout=5.0)
        conn.execute("""
            CREATE TABLE IF NOT EXISTS process_state_registry (
                pid INTEGER PRIMARY KEY,
                name TEXT,
                create_time REAL,
                original_nice INTEGER,
                original_affinity TEXT,
                original_ionice TEXT,
                policy TEXT,
                timestamp REAL
            )
        """)
        conn.commit()
        conn.close()
    except Exception:
        pass


def _db_save(pid: int, data: dict, db_path: str | None = None):
    target_db = _resolve_db_path(db_path)
    try:
        _init_db(target_db)
        conn = sqlite3.connect(target_db, timeout=5.0)
        conn.execute("""
            INSERT OR REPLACE INTO process_state_registry
            (pid, name, create_time, original_nice, original_affinity, original_ionice, policy, timestamp)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?)
        """, (
            pid,
            data.get("name", ""),
            data.get("create_time", 0.0),
            data.get("original_nice", 0),
            json.dumps(data.get("original_affinity") or []),
            str(data.get("original_ionice") or ""),
            data.get("policy", "DEFAULT"),
            data.get("timestamp", time.time()),
        ))
        conn.commit()
        conn.close()
    except Exception:
        pass


def _db_delete(pid: int, db_path: str | None = None):
    target_db = _resolve_db_path(db_path)
    if not os.path.exists(target_db):
        return
    try:
        conn = sqlite3.connect(target_db, timeout=5.0)
        conn.execute("DELETE FROM process_state_registry WHERE pid = ?", (pid,))
        conn.commit()
        conn.close()
    except Exception:
        pass


def _db_clear(db_path: str | None = None):
    target_db = _resolve_db_path(db_path)
    if not os.path.exists(target_db):
        return
    try:
        conn = sqlite3.connect(target_db, timeout=5.0)
        conn.execute("DELETE FROM process_state_registry")
        conn.commit()
        conn.close()
    except Exception:
        pass


def _db_load(db_path: str | None = None):
    """Loads surviving tracked processes from SQLite into in-memory registry without mutating the DB."""
    global _registry, _loaded_db_path
    target_db = _resolve_db_path(db_path)
    _loaded_db_path = target_db
    if not os.path.exists(target_db):
        return
    try:
        conn = sqlite3.connect(f"file:{target_db}?mode=ro", uri=True, timeout=5.0)
        try:
            rows = conn.execute(
                "SELECT pid, name, create_time, original_nice, original_affinity, "
                "original_ionice, policy, timestamp FROM process_state_registry"
            ).fetchall()
        finally:
            conn.close()
        for r in rows:
            pid = r[0]
            if pid not in _registry:
                try:
                    aff = json.loads(r[4]) if r[4] else []
                except Exception:
                    aff = []
                _registry[pid] = {
                    "pid": pid,
                    "name": r[1],
                    "create_time": r[2],
                    "original_nice": r[3],
                    "original_affinity": aff,
                    "original_ionice": r[5],
                    "policy": r[6],
                    "timestamp": r[7],
                }
    except Exception:
        pass


def _ensure_loaded(db_path: str | None = None) -> str:
    global _loaded_db_path
    target_db = _resolve_db_path(db_path)
    if _loaded_db_path != target_db:
        _registry.clear()
        _db_load(target_db)
    return target_db


def save_original(
    proc_or_pid: int | psutil.Process,
    policy_name: str = "DEFAULT",
    db_path: str | None = None,
) -> bool:
    """Saves original process scheduling parameters before optimization.

    Prevents duplicate overwrites (preserves initial state before ANY optimization).
    Uses create_time to protect against PID reuse.
    """
    target_db = _ensure_loaded(db_path)
    try:
        proc = proc_or_pid if isinstance(proc_or_pid, psutil.Process) else psutil.Process(proc_or_pid)
        pid = proc.pid

        # If already tracked, preserve original initial parameters
        if pid in _registry:
            return True

        create_time = proc.create_time()
        name = proc.name()

        # Capture original parameters safely
        nice = proc.nice()
        try:
            affinity = proc.cpu_affinity()
        except (psutil.AccessDenied, AttributeError):
            affinity = []

        try:
            ionice = proc.ionice()
        except (psutil.AccessDenied, AttributeError):
            ionice = None

        state_entry = {
            "pid": pid,
            "name": name,
            "create_time": create_time,
            "original_nice": nice,
            "original_affinity": affinity,
            "original_ionice": ionice,
            "policy": policy_name,
            "timestamp": time.time(),
        }
        _registry[pid] = state_entry
        _db_save(pid, state_entry, db_path=target_db)
        return True

    except (psutil.NoSuchProcess, psutil.AccessDenied, psutil.ZombieProcess):
        return False


def restore_process(pid: int, db_path: str | None = None) -> bool:
    """Restores saved scheduling parameters to a specific process."""
    target_db = _ensure_loaded(db_path)
    if pid not in _registry:
        return False

    data = _registry[pid]
    try:
        proc = psutil.Process(pid)

        # Anti-PID reuse check: verify create_time matches
        if abs(proc.create_time() - data["create_time"]) > 1.0:
            del _registry[pid]
            _db_delete(pid, db_path=target_db)
            return False

        nice_restored = True
        # Restore nice priority
        try:
            if proc.nice() != data["original_nice"]:
                proc.nice(data["original_nice"])
        except psutil.AccessDenied:
            nice_restored = False
        except psutil.NoSuchProcess:
            del _registry[pid]
            _db_delete(pid, db_path=target_db)
            return False

        # Restore CPU affinity if it was recorded
        if data.get("original_affinity"):
            try:
                proc.cpu_affinity(data["original_affinity"])
            except (psutil.AccessDenied, psutil.NoSuchProcess, ValueError):
                pass

        # Restore I/O priority
        if data.get("original_ionice") is not None:
            try:
                io = data["original_ionice"]
                if hasattr(io, "ioclass") and hasattr(io, "value"):
                    proc.ionice(io.ioclass, io.value)
                elif hasattr(proc, "ionice"):
                    proc.ionice(io)
            except Exception:
                pass

        if nice_restored:
            del _registry[pid]
            _db_delete(pid, db_path=target_db)
            return True

        # If nice restoration was blocked by Linux privilege constraints, keep tracked
        return False

    except (psutil.NoSuchProcess, psutil.ZombieProcess):
        del _registry[pid]
        _db_delete(pid, db_path=target_db)
        return False


def restore_all(db_path: str | None = None) -> int:
    """Restores all tracked processes to their original scheduling parameters."""
    target_db = _ensure_loaded(db_path)
    restored_count = 0
    pids = list(_registry.keys())

    for pid in pids:
        if restore_process(pid, db_path=target_db):
            restored_count += 1

    return restored_count


def is_tracked(pid: int, db_path: str | None = None) -> bool:
    """Returns True if the PID is currently tracked in the state registry."""
    _ensure_loaded(db_path)
    return pid in _registry


def get_tracked_pids(db_path: str | None = None) -> list[int]:
    """Returns a list of all currently tracked PIDs."""
    _ensure_loaded(db_path)
    return list(_registry.keys())


def clear_registry(db_path: str | None = None):
    """Wipes the state registry (primarily for testing)."""
    global _loaded_db_path
    target_db = _resolve_db_path(db_path)
    _registry.clear()
    _loaded_db_path = target_db
    _db_clear(target_db)


if __name__ == "__main__":
    import tempfile

    with tempfile.TemporaryDirectory() as _tmpdir:
        _test_db = os.path.join(_tmpdir, "process_state_self_test.db")
        current_proc = psutil.Process()
        saved = save_original(current_proc, "TEST", db_path=_test_db)
        assert saved is True
        assert is_tracked(current_proc.pid, db_path=_test_db) is True
        restored = restore_process(current_proc.pid, db_path=_test_db)
        assert restored is True
        assert is_tracked(current_proc.pid, db_path=_test_db) is False
        clear_registry(db_path=_test_db)
    print("[✔] process_state registry and rollback tests passed successfully.")
