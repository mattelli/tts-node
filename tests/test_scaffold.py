"""Scaffold checks: the node pack's required layout exists.

These are deliberately dependency-free so they can run before any of the pack's
runtime requirements are installed.
"""

from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent

REQUIRED_FILES = [
    "__init__.py",
    "requirements.txt",
    "README.md",
    "NOTICE",
    "LICENSE",
    "pytest.ini",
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


def test_the_root_init_is_the_node_pack_entry_point() -> None:
    """InvokeAI requires an ``__init__.py`` at the repository root; without it the
    pack is not loaded at all."""
    assert (REPO_ROOT / "__init__.py").is_file()
