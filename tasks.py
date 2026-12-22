"""Cross-platform task runner mirroring the Makefile targets."""

from __future__ import annotations

import argparse
import subprocess
import sys

TASKS: dict[str, list[list[str]]] = {
    "data": [
        [sys.executable, "-m", "src.data.download"],
        [sys.executable, "-m", "src.data.load"],
    ],
    "features": [[sys.executable, "-m", "src.features.build"]],
    "train": [[sys.executable, "-m", "src.models.train"]],
    "evaluate": [[sys.executable, "-m", "src.evaluation.final"]],
    "test": [[sys.executable, "-m", "pytest", "-q"]],
    "lint": [[sys.executable, "-m", "ruff", "check", "."]],
}
TASKS["all"] = TASKS["data"] + TASKS["features"] + TASKS["train"] + TASKS["evaluate"]


def run_task(name: str) -> int:
    """Execute each command configured for the given task target."""
    if name not in TASKS:
        raise ValueError(f"Unknown task {name!r}; expected one of {sorted(TASKS)}")
    for command in TASKS[name]:
        result = subprocess.run(command, check=False)
        if result.returncode != 0:
            return result.returncode
    return 0


def main(argv: list[str] | None = None) -> int:
    """Parse CLI task target and run its command sequence."""
    parser = argparse.ArgumentParser(description="Run project pipeline tasks.")
    parser.add_argument("task", choices=sorted(TASKS), help="Target pipeline stage to run.")
    args = parser.parse_args(argv)
    return run_task(args.task)


if __name__ == "__main__":
    raise SystemExit(main())
