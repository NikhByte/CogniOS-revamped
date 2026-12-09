"""Optional native desktop shell (`pip install ".[desktop]"`) for the Streamlit dashboard."""

from __future__ import annotations

import importlib.util
import sys


def desktop_ui_missing_message() -> str:
    """Return user-facing instructions when optional PySide6 QtWebEngine dependencies are absent."""
    return (
        "Desktop UI ('--ui desktop') requires the optional 'desktop' extra (PySide6>=6.7.0). "
        "Launch in your browser with 'python main.py --ui browser' (default) or install: "
        'pip install ".[desktop]"'
    )


def is_desktop_ui_available() -> bool:
    """Return True only when PySide6 QtCore, QtWidgets, and QtWebEngineWidgets are importable."""
    try:
        return all(
            importlib.util.find_spec(mod) is not None
            for mod in ("PySide6.QtCore", "PySide6.QtWebEngineWidgets", "PySide6.QtWidgets")
        )
    except (ImportError, ModuleNotFoundError, ValueError):
        return False


def run_dashboard(url: str = "http://127.0.0.1:8501") -> int:
    try:
        from PySide6.QtCore import QUrl
        from PySide6.QtWebEngineWidgets import QWebEngineView
        from PySide6.QtWidgets import QApplication, QMainWindow
    except ImportError as exc:
        raise RuntimeError(desktop_ui_missing_message()) from exc

    app = QApplication(sys.argv)
    window = QMainWindow()
    window.setWindowTitle("CogniOS - System Observability")
    window.resize(1440, 900)

    view = QWebEngineView()
    view.setUrl(QUrl(url))
    window.setCentralWidget(view)
    window.show()

    return app.exec()
