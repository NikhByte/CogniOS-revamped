from __future__ import annotations

import configparser
import pathlib
import unittest


ROOT = pathlib.Path(__file__).resolve().parents[1]
INSTALLER = (ROOT / "install.sh").read_text(encoding="utf-8")
UNINSTALLER = (ROOT / "uninstall.sh").read_text(encoding="utf-8")
UNIT_DIR = ROOT / "packaging" / "systemd" / "user"
SLICE_NAMES = (
    "cognios.slice",
    "cognios-foreground.slice",
    "cognios-background.slice",
)


def _read_unit(name: str) -> configparser.ConfigParser:
    parser = configparser.ConfigParser(interpolation=None)
    parser.optionxform = str
    parser.read(UNIT_DIR / name, encoding="utf-8")
    return parser


class InstallerCgroupSupportTests(unittest.TestCase):
    def test_01_slice_units_are_neutral_and_accounting_only(self) -> None:
        for name in SLICE_NAMES:
            with self.subTest(name=name):
                unit = _read_unit(name)
                self.assertEqual(unit["Slice"]["CPUWeight"], "100")
                self.assertEqual(unit["Slice"]["IOWeight"], "100")
                self.assertEqual(unit["Slice"]["IOAccounting"], "yes")
                self.assertEqual(unit["Slice"]["MemoryAccounting"], "yes")
                self.assertNotIn("AllowedCPUs", unit["Slice"])
                self.assertNotIn("MemoryMax", unit["Slice"])
                self.assertNotIn("TasksMax", unit["Slice"])

    def test_02_installer_copies_all_slices_and_detects_advisory_mode(self) -> None:
        for name in SLICE_NAMES:
            self.assertIn(name, INSTALLER)
        self.assertIn("stat -fc %T /sys/fs/cgroup", INSTALLER)
        self.assertIn("Advisory Only mode", INSTALLER)
        self.assertIn("transient-scope change", INSTALLER)

    def test_03_installer_never_grants_scheduling_privilege(self) -> None:
        self.assertNotIn("AmbientCapabilities", INSTALLER)
        self.assertNotIn("CAP_SYS_NICE", INSTALLER)
        self.assertIn("NoNewPrivileges=true", INSTALLER)

    def test_04_static_units_do_not_attach_processes_to_slices(self) -> None:
        for name in SLICE_NAMES:
            with self.subTest(name=name):
                text = (UNIT_DIR / name).read_text(encoding="utf-8")
                self.assertNotIn("PIDs=", text)
                self.assertNotIn("AttachProcessesToUnit", text)
                self.assertNotIn("ExecStart", text)

    def test_05_uninstaller_removes_every_installed_slice(self) -> None:
        for name in SLICE_NAMES:
            self.assertIn(f"rm -f /etc/systemd/user/{name}", UNINSTALLER)


if __name__ == "__main__":
    unittest.main()
