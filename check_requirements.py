"""
CogniOS - Automatic Dependency Checker and .venv Installer.

Checks required packages directly against requirements.txt and installs
missing modules strictly inside the project's .venv virtual environment.
"""

import sys
import os
import subprocess
import importlib.util

# Map PyPI package names to their Python import module names
PACKAGE_TO_MODULE_MAP = {
    "scikit-learn": "sklearn",
    "python-dotenv": "dotenv",
    "pyside6": "PySide6",
    "umap-learn": "umap",
    "google-genai": "google.genai",
    "pyyaml": "yaml",
    "pillow": "PIL",
    "beautifulsoup4": "bs4",
}


def get_base_dir() -> str:
    """Returns the project base directory."""
    return os.path.dirname(os.path.abspath(__file__))


def get_venv_python() -> str | None:
    """Finds project .venv python executable if available."""
    base_dir = get_base_dir()
    if sys.platform == "win32":
        venv_py = os.path.join(base_dir, ".venv", "Scripts", "python.exe")
    else:
        venv_py = os.path.join(base_dir, ".venv", "bin", "python")
    return venv_py if os.path.isfile(venv_py) else None


def get_module_name(package_name: str) -> str:
    """Normalize package name to importable Python module name."""
    clean_name = package_name.strip().split(";")[0].split("#")[0].strip()
    for op in [">=", "<=", "==", "~=", "!=", ">", "<"]:
        if op in clean_name:
            clean_name = clean_name.split(op)[0].strip()
    
    clean_lower = clean_name.lower()
    if clean_lower in PACKAGE_TO_MODULE_MAP:
        return PACKAGE_TO_MODULE_MAP[clean_lower]
    
    return clean_name.replace("-", "_")


def is_module_installed(module_name: str) -> bool:
    """Check if a module is importable in the current environment."""
    try:
        if "." in module_name:
            top_level = module_name.split(".")[0]
            if importlib.util.find_spec(top_level) is None:
                return False
        return importlib.util.find_spec(module_name) is not None
    except (ImportError, ValueError, AttributeError):
        return False


def get_requirements_filepath() -> str:
    """Find requirements.txt path relative to this script."""
    return os.path.join(get_base_dir(), "requirements.txt")


def parse_requirements(req_file: str = None) -> list[str]:
    """Parse requirement lines directly from requirements.txt."""
    if req_file is None:
        req_file = get_requirements_filepath()

    if not os.path.isfile(req_file):
        return []

    requirements = []
    with open(req_file, "r", encoding="utf-8") as f:
        for line in f:
            line = line.split("#", 1)[0].strip()
            if line:
                requirements.append(line)
    return requirements


def check_missing_packages(req_file: str = None) -> list[tuple[str, str]]:
    """
    Returns a list of tuples: (raw_requirement_spec, package_name)
    for packages missing in the current Python runtime.
    """
    requirements = parse_requirements(req_file)
    missing = []

    for req in requirements:
        mod_name = get_module_name(req)
        if not is_module_installed(mod_name):
            pkg_name = req.strip().split(";")[0].strip()
            for op in [">=", "<=", "==", "~=", "!=", ">", "<"]:
                if op in pkg_name:
                    pkg_name = pkg_name.split(op)[0].strip()
            missing.append((req, pkg_name))

    return missing


def _print_setup_instructions(req_file: str | None = None) -> None:
    """Print manual .venv creation and dependency installation instructions."""
    base_dir = get_base_dir()
    venv_dir = os.path.join(base_dir, ".venv")
    if sys.platform == "win32":
        venv_py_cmd = os.path.join(venv_dir, "Scripts", "python.exe")
        py_cmd = "python"
    else:
        venv_py_cmd = os.path.join(venv_dir, "bin", "python")
        py_cmd = "python3"
    manifest_path = req_file or get_requirements_filepath()
    print(
        "\n[!] CogniOS requires a dedicated .venv environment with requirements.txt installed.\n"
        "    Set up the virtual environment manually:\n"
        f"      {py_cmd} -m venv {venv_dir}\n"
        f"      {venv_py_cmd} -m pip install -r {manifest_path}"
    )


def install_packages(packages: list[str]) -> bool:
    """Install missing packages strictly inside the project's .venv environment."""
    if not packages:
        return True

    venv_py = get_venv_python()
    if not venv_py:
        print("[!] Dedicated .venv virtual environment not found; refusing to modify system Python packages.")
        _print_setup_instructions()
        return False

    print(f"\n[CogniOS Dependency Manager] Installing missing package(s): {', '.join(packages)}...")
    print(f"[i] Using .venv Python executable: {venv_py}")

    cmd = [venv_py, "-m", "pip", "install"] + packages

    try:
        process = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
        if process.returncode == 0:
            print(f"[✔] Successfully installed: {', '.join(packages)}")
            return True

        print(f"[!] Warning: .venv pip installation failed:\n{process.stderr}")
        _print_setup_instructions()
        return False
    except Exception as e:
        print(f"[!] Error executing pip install: {e}")
        _print_setup_instructions()
        return False


def ensure_requirements(auto_install: bool = True, quiet: bool = False) -> bool:
    """
    Main entry point: Checks dependencies against requirements.txt and installs
    missing packages into .venv when available.
    """
    req_file = get_requirements_filepath()
    if not os.path.isfile(req_file):
        print(f"[!] Requirements file not found: {req_file}")
        _print_setup_instructions(req_file)
        return False

    missing_items = check_missing_packages(req_file)

    if not missing_items:
        if not quiet:
            print("[✔] CogniOS Dependency Check: All required modules are installed and available.")
        return True

    missing_pkgs = [pkg for req, pkg in missing_items]
    missing_specs = [req for req, pkg in missing_items]

    if not quiet:
        print("\n" + "=" * 60)
        print("🔍 CogniOS Dependency Checker")
        print("=" * 60)
        print(f"Missing modules detected ({len(missing_pkgs)}): {', '.join(missing_pkgs)}")

    if auto_install:
        if not quiet:
            print("📦 Attempting installation in .venv...")
        return install_packages(missing_specs)

    print("\n[!] Auto-install disabled while required modules are missing.")
    _print_setup_instructions(req_file)
    return False


if __name__ == "__main__":
    print("Executing CogniOS Requirements Checker & Auto-Installer...")
    success = ensure_requirements(auto_install=True, quiet=False)
    if success:
        print("\n🎉 All requirements verified!")
    else:
        print("\n⚠️ Requirements check completed with warnings.")
