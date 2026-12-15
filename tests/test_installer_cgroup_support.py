from __future__ import annotations

import pathlib
import unittest


ROOT = pathlib.Path(__file__).resolve().parents[1]
INSTALLER = (ROOT / "install.sh").read_text(encoding="utf-8")


class UserInstallerTests(unittest.TestCase):
    def test_01_installs_a_user_unit_without_root(self) -> None:
        self.assertIn("EUID != 0", INSTALLER)
        self.assertIn(".config}/systemd/user", INSTALLER)
        self.assertIn("systemctl --user enable --now cognios.service", INSTALLER)
        for forbidden in ("sudo ", "/opt/cognios", "/etc/systemd", "--global", "ExecStartPre=/bin/sleep"):
            self.assertNotIn(forbidden, INSTALLER)

    def test_02_unit_points_at_the_checkout_and_restores_on_stop(self) -> None:
        self.assertIn("WorkingDirectory=$REPO_DIR", INSTALLER)
        self.assertIn("ExecStopPost=$VENV_PYTHON -m focusos.cgroup_actuator --restore-all", INSTALLER)
        self.assertIn("NoNewPrivileges=true", INSTALLER)
        self.assertNotIn("AmbientCapabilities", INSTALLER)
        self.assertNotIn("CAP_SYS_NICE", INSTALLER)

    def test_03_uninstall_restores_throttling_and_purge_is_explicit(self) -> None:
        self.assertIn("--uninstall", INSTALLER)
        self.assertIn("--purge", INSTALLER)
        self.assertIn("focusos.cgroup_actuator --restore-all", INSTALLER.split("uninstall() {")[1].split("\n}\n")[0])
        self.assertIn("disable --now cognios.service", INSTALLER)

    def test_04b_installs_locked_versions_when_uv_is_available(self) -> None:
        self.assertIn("uv sync --frozen", INSTALLER)
        self.assertIn("command -v uv", INSTALLER)

    def test_04c_gnome_extension_is_optional_and_removed_on_uninstall(self) -> None:
        import json

        self.assertIn("--gnome-extension) WITH_GNOME_EXT=true", INSTALLER)
        uninstall = INSTALLER.split("uninstall() {")[1].split("\n}\n")[0]
        self.assertIn('rm -rf -- "$EXT_DIR"', uninstall)
        ext = ROOT / "extras" / "gnome-extension" / "cognios-focus@cognios.local"
        meta = json.loads((ext / "metadata.json").read_text(encoding="utf-8"))
        self.assertEqual(meta["uuid"], "cognios-focus@cognios.local")
        js = (ext / "extension.js").read_text(encoding="utf-8")
        self.assertIn("org.cognios.Focus", js)
        self.assertIn("GetFocused", js)

    def test_04_old_slice_packaging_is_gone(self) -> None:
        self.assertFalse((ROOT / "packaging").exists())
        self.assertFalse((ROOT / "uninstall.sh").exists())

    def test_05_messages_only_name_installer_options_that_exist(self) -> None:
        import re

        for path in ROOT.rglob("*"):
            if path.suffix not in {".py", ".sh", ".md"} or ".venv" in path.parts or "tests" in path.parts:
                continue
            for flag in re.findall(r"install\.sh (--[a-z-]+)", path.read_text(encoding="utf-8", errors="ignore")):
                self.assertTrue(f"{flag})" in INSTALLER, f"{path.relative_to(ROOT)} mentions install.sh {flag}")


if __name__ == "__main__":
    unittest.main()
