"""Per-layer file logging setup, no console output.

Logs go to ``<repo>/logs`` (or ``$COGNIOS_LOG_DIR``), one file per layer, each
rotated at ``LOG_MAX_BYTES`` with ``LOG_BACKUPS`` old copies, so a daemon that
runs for months never fills the disk.
"""
import logging
import os
from logging.handlers import RotatingFileHandler
from pathlib import Path

LOG_MAX_BYTES = 1024 * 1024
LOG_BACKUPS = 2


def log_dir() -> Path:
    override = os.environ.get("COGNIOS_LOG_DIR")
    return Path(override) if override else Path(__file__).resolve().parent / "logs"


def get_layer_logger(name: str) -> logging.Logger:
    logger = logging.getLogger(f"cognios.{name}")
    if not logger.handlers:
        directory = log_dir()
        directory.mkdir(parents=True, exist_ok=True)
        handler = RotatingFileHandler(
            directory / f"{name}.log", maxBytes=LOG_MAX_BYTES, backupCount=LOG_BACKUPS, encoding="utf-8"
        )
        handler.setFormatter(logging.Formatter('%(asctime)s - %(levelname)s - %(message)s'))
        logger.addHandler(handler)
        logger.setLevel(logging.INFO)
        logger.propagate = False
    return logger
