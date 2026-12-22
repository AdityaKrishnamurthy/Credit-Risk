"""Smoke tests verifying project structure and task definitions."""

from __future__ import annotations

from pathlib import Path

import tasks


def test_required_directories_exist() -> None:
    """Confirm core project directories exist at repository root."""
    root = Path(__file__).resolve().parent.parent
    for rel in [
        "src/data",
        "src/features",
        "src/models",
        "src/evaluation",
        "sql",
        "notebooks",
        "api",
        "dashboard",
        "tests",
        "docs/notes",
    ]:
        assert (root / rel).is_dir(), f"Missing expected directory: {rel}"


def test_task_targets_defined() -> None:
    """Confirm expected pipeline targets exist in tasks.py."""
    for target in ("data", "features", "train", "evaluate", "test", "lint", "all"):
        assert target in tasks.TASKS
