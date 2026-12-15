from __future__ import annotations

import pathlib
import subprocess
import unittest


ROOT = pathlib.Path(__file__).resolve().parents[1]
INSTALLER = (ROOT / "install.sh").read_text(encoding="utf-8")
START_SH = (ROOT / "start.sh").read_text(encoding="utf-8")
START_BAT = (ROOT / "start.bat").read_text(encoding="utf-8")
CI = (ROOT / ".github" / "workflows" / "code-health.yml").read_text(encoding="utf-8")
README = (ROOT / "README.md").read_text(encoding="utf-8")

ACTIVE_KERNEL_ASSERTION = (
    "import focusos_kernel; from focusos.kernel import is_rust_kernel_active; "
    "assert is_rust_kernel_active()"
)


class RustRuntimePackagingContractTests(unittest.TestCase):
    def test_01_shell_launchers_are_valid_and_linux_only(self) -> None:
        for name in ("install.sh", "start.sh"):
            result = subprocess.run(
                ["bash", "-n", str(ROOT / name)], capture_output=True, text=True, check=False
            )
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertIn("uname -s", (ROOT / name).read_text(encoding="utf-8"))
            self.assertIn("supports Linux only", (ROOT / name).read_text(encoding="utf-8"))

        self.assertIn("supports Linux only", START_BAT)
        self.assertIn("exit /b 1", START_BAT)
        self.assertNotIn("python -m venv", START_BAT.lower())

    def test_02_installer_requires_builds_and_verifies_rust(self) -> None:
        self.assertIn("maturin>=1.7,<2", INSTALLER)
        self.assertIn("maturin develop --locked --release", INSTALLER)
        self.assertIn(ACTIVE_KERNEL_ASSERTION, INSTALLER)
        self.assertIn("Rust cargo/rustc are required", INSTALLER)
        self.assertIn("Failed to build the required focusos_kernel", INSTALLER)
        self.assertNotIn("falling back to pure Python", INSTALLER)

    def test_03_dashboard_launcher_runs_streamlit_and_needs_the_venv(self) -> None:
        self.assertIn("streamlit run dashboard/app.py", START_SH)
        self.assertIn("--server.address=127.0.0.1", START_SH)
        self.assertIn("run ./install.sh first", START_SH)
        self.assertNotIn("pip install", START_SH)

    def test_04_ci_and_docs_publish_the_same_contract(self) -> None:
        self.assertIn("maturin>=1.7,<2", CI)
        self.assertIn("maturin develop --locked --release", CI)
        self.assertIn(ACTIVE_KERNEL_ASSERTION, CI)
        self.assertIn("CogniOS supports Linux only", README)
        self.assertIn("Python 3.11+ and a Rust toolchain", README)
        self.assertIn("maturin>=1.7,<2", README)


if __name__ == "__main__":
    unittest.main()
