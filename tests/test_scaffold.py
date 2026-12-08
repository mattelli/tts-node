"""Scaffold checks: the node pack's required layout exists.

These are deliberately dependency-free so they can run before any of the pack's
runtime requirements are installed.
"""

from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent

REQUIRED_FILES = [
    "requirements.txt",
    "README.md",
    "NOTICE",
    "LICENSE",
]

REQUIRED_PACKAGES = [
    "nodes",
    "vendor",
    "utils",
    "tests",
]


def test_required_files_exist() -> None:
    for name in REQUIRED_FILES:
        assert (REPO_ROOT / name).is_file(), f"missing required file: {name}"


def test_required_dirs_are_packages() -> None:
    for name in REQUIRED_PACKAGES:
        assert (REPO_ROOT / name / "__init__.py").is_file(), f"missing package: {name}/__init__.py"
