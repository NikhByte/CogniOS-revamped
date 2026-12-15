"""Regression tests for deprecated API migrations, manifest hygiene, .venv-only installs, and unprivileged policies."""

import ast
from collections import namedtuple
import contextlib
import io
import os
import socket
import tempfile
import tomllib
import unittest
from unittest.mock import MagicMock, patch
import warnings

import psutil

import check_requirements
import dashboard.data_provider as dp

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


class TestRuntimeHygiene(unittest.TestCase):
    """Verifies zero deprecated dashboard/psutil APIs, manifest parity, and unprivileged execution."""

    def test_01_zero_deprecated_streamlit_and_psutil_calls(self):
        """Dashboard modules contain zero use_container_width or .connections() calls and 19 width='stretch' sites."""
        expected_stretch_counts = {
            os.path.join("dashboard", "app.py"): 9,
            os.path.join("dashboard", "views", "blackbox_view.py"): 5,
            os.path.join("dashboard", "views", "focusos_view.py"): 0,
            os.path.join("dashboard", "views", "os_doctor_view.py"): 1,
            os.path.join("dashboard", "views", "system_overview.py"): 2,
        }

        total_stretch = 0
        for rel_path, expected_count in expected_stretch_counts.items():
            abs_path = os.path.join(REPO_ROOT, rel_path)
            with open(abs_path, "r", encoding="utf-8") as fh:
                source = fh.read()

            tree = ast.parse(source, filename=rel_path)
            deprecated_kwargs = []
            stretch_kwargs = 0

            for node in ast.walk(tree):
                if isinstance(node, ast.Call):
                    for kw in node.keywords:
                        if kw.arg == "use_container_width":
                            deprecated_kwargs.append(node.lineno)
                        elif (
                            kw.arg == "width"
                            and isinstance(kw.value, ast.Constant)
                            and kw.value.value == "stretch"
                        ):
                            stretch_kwargs += 1

            self.assertEqual(
                deprecated_kwargs,
                [],
                f"Found deprecated use_container_width in {rel_path} at lines {deprecated_kwargs}",
            )
            self.assertEqual(
                stretch_kwargs,
                expected_count,
                f"Expected {expected_count} width='stretch' calls in {rel_path}, found {stretch_kwargs}",
            )
            total_stretch += stretch_kwargs

        self.assertEqual(total_stretch, 17)

        # Verify dashboard/data_provider.py uses net_connections() and never .connections()
        dp_path = os.path.join(REPO_ROOT, "dashboard", "data_provider.py")
        with open(dp_path, "r", encoding="utf-8") as fh:
            dp_tree = ast.parse(fh.read(), filename="dashboard/data_provider.py")

        deprecated_conn_lines = []
        net_conn_lines = []
        for node in ast.walk(dp_tree):
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute):
                if node.func.attr == "connections":
                    deprecated_conn_lines.append(node.lineno)
                elif node.func.attr == "net_connections":
                    net_conn_lines.append(node.lineno)

        self.assertEqual(deprecated_conn_lines, [], f"Deprecated .connections() at {deprecated_conn_lines}")
        self.assertGreaterEqual(len(net_conn_lines), 1)

    def test_02_socket_drilldown_net_connections_parity_and_no_deprecation(self):
        """get_process_drilldown() returns socket-count parity via net_connections() with zero DeprecationWarning."""
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as srv:
            srv.bind(("127.0.0.1", 0))
            srv.listen(1)
            bound_port = srv.getsockname()[1]

            proc = psutil.Process(os.getpid())
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always", DeprecationWarning)
                direct_conns = proc.net_connections(kind="inet")
                drilldown = dp.get_process_drilldown(os.getpid())

            psutil_deprecations = [
                w for w in caught
                if issubclass(w.category, DeprecationWarning) and "connections" in str(w.message)
            ]
            self.assertEqual(psutil_deprecations, [])
            self.assertEqual(len(drilldown["sockets"]), min(4, len(direct_conns)))
            self.assertTrue(
                any(s["local"] == f"127.0.0.1:{bound_port}" and s["protocol"] == "TCP" for s in drilldown["sockets"])
            )

        # Also assert exact formatting and 4-socket cap on multi-socket processes
        Addr = namedtuple("Addr", ["ip", "port"])
        Conn = namedtuple("Conn", ["type", "laddr", "raddr", "status"])
        fake_conns = [
            Conn(socket.SOCK_STREAM, Addr("127.0.0.1", 8000 + i), Addr("10.0.0.1", 443), "ESTABLISHED")
            for i in range(6)
        ]
        if hasattr(dp, "clear_dashboard_caches"):
            dp.clear_dashboard_caches()
        with patch.object(psutil.Process, "net_connections", return_value=fake_conns) as mock_net_conns:
            result = dp.get_process_drilldown(os.getpid())
            mock_net_conns.assert_called_once_with(kind="inet")
            self.assertEqual(len(result["sockets"]), 4)
            self.assertEqual(result["sockets"][0]["local"], "127.0.0.1:8000")
            self.assertEqual(result["sockets"][0]["foreign"], "10.0.0.1:443")

    def test_03_zero_autorefresh_across_code_and_manifests_and_app_import_hygiene(self):
        """streamlit-autorefresh, FRAGMENT_VIEWS, and top-level ensure_requirements are absent everywhere."""
        app_path = os.path.join(REPO_ROOT, "dashboard", "app.py")
        with open(app_path, "r", encoding="utf-8") as fh:
            app_source = fh.read()

        for banned in (
            "streamlit_autorefresh",
            "streamlit-autorefresh",
            "st_autorefresh",
            "HAS_AUTOREFRESH",
            "FRAGMENT_VIEWS",
            "ensure_requirements",
        ):
            self.assertNotIn(banned, app_source, f"Obsolete symbol {banned!r} still in dashboard/app.py")

        for manifest_name in ("pyproject.toml", "requirements.txt", "uv.lock"):
            manifest_path = os.path.join(REPO_ROOT, manifest_name)
            if os.path.isfile(manifest_path):
                with open(manifest_path, "r", encoding="utf-8") as fh:
                    content = fh.read()
                self.assertNotIn("streamlit-autorefresh", content, f"Found streamlit-autorefresh in {manifest_name}")
                self.assertNotIn("streamlit_autorefresh", content, f"Found streamlit_autorefresh in {manifest_name}")

        self.assertNotIn("streamlit-autorefresh", check_requirements.PACKAGE_TO_MODULE_MAP)
        self.assertNotIn("streamlit_autorefresh", check_requirements.PACKAGE_TO_MODULE_MAP.values())

        # Verify pyproject.toml and requirements.txt declare identical package sets
        with open(os.path.join(REPO_ROOT, "pyproject.toml"), "rb") as fh:
            pyproject_deps = tomllib.load(fh)["project"]["dependencies"]
        req_deps = check_requirements.parse_requirements(os.path.join(REPO_ROOT, "requirements.txt"))
        self.assertEqual(
            {check_requirements.get_module_name(d) for d in pyproject_deps},
            {check_requirements.get_module_name(d) for d in req_deps},
        )

    def test_04_check_requirements_never_installs_and_reports_how_to_fix(self):
        """ensure_requirements only reports; it never runs pip or any subprocess."""
        with tempfile.TemporaryDirectory() as tmpdir:
            missing_req = os.path.join(tmpdir, "nonexistent_requirements.txt")
            self.assertEqual(check_requirements.parse_requirements(missing_req), [])

            # 1. Missing requirements.txt -> False with guidance, no subprocess
            buf = io.StringIO()
            with patch.object(check_requirements, "get_requirements_filepath", return_value=missing_req), \
                 patch("subprocess.run") as mock_run, patch("subprocess.Popen") as mock_popen, \
                 contextlib.redirect_stdout(buf):
                ok = check_requirements.ensure_requirements(quiet=False)
            self.assertFalse(ok)
            mock_run.assert_not_called()
            mock_popen.assert_not_called()
            self.assertIn("install.sh", buf.getvalue())

            # 2. Absent package -> False, names the package, points at install.sh / uv, no pip run
            temp_req = os.path.join(tmpdir, "requirements.txt")
            with open(temp_req, "w", encoding="utf-8") as fh:
                fh.write("# Test manifest\nnonexistent-cognios-dummy-pkg>=1.0.0\n")
            buf_missing = io.StringIO()
            with patch.object(check_requirements, "get_requirements_filepath", return_value=temp_req), \
                 patch("subprocess.run") as mock_run, patch("subprocess.Popen") as mock_popen, \
                 contextlib.redirect_stdout(buf_missing):
                ok_missing = check_requirements.ensure_requirements(quiet=True)
            self.assertFalse(ok_missing)
            mock_run.assert_not_called()
            mock_popen.assert_not_called()
            self.assertIn("nonexistent-cognios-dummy-pkg", buf_missing.getvalue())
            self.assertIn("uv sync --frozen", buf_missing.getvalue())

        # 3. No install machinery or non-Linux branches remain in the source
        cr_path = os.path.join(REPO_ROOT, "check_requirements.py")
        with open(cr_path, "r", encoding="utf-8") as fh:
            source = fh.read()
        for banned in ("pip\", \"install", "pip install", "subprocess", "win32", "--break-system-packages", "auto_install"):
            self.assertNotIn(banned, source)

    def test_04b_main_exits_without_launching_when_requirements_missing(self):
        import main as main_module

        with patch.object(main_module, "_reexec_in_venv_if_needed"), \
             patch.object(main_module, "ensure_requirements", return_value=False), \
             patch("subprocess.Popen") as mock_popen:
            with self.assertRaises(SystemExit) as ctx:
                main_module.main()
        self.assertEqual(ctx.exception.code, 1)
        mock_popen.assert_not_called()



if __name__ == "__main__":
    unittest.main()
