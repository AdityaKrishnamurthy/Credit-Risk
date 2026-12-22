"""Local MLflow experiment tracking helper backed by SQLite in mlruns/."""

from __future__ import annotations

import os
import subprocess
from pathlib import Path
from typing import Any

import mlflow

from src.evaluation.cv import CVResult

DEFAULT_MLRUNS_DIR = Path("mlruns")


def get_git_commit() -> str:
    """Return short HEAD commit hash or 'unknown' outside a git repository."""
    try:
        out = subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"],
            text=True,
            stderr=subprocess.DEVNULL,
        )
        return out.strip() or "unknown"
    except Exception:
        return "unknown"


def configure_mlflow(mlruns_dir: Path = DEFAULT_MLRUNS_DIR) -> str:
    """Configure MLflow to store runs in a local SQLite database under mlruns/."""
    os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")
    mlruns_dir.mkdir(parents=True, exist_ok=True)
    db_path = (mlruns_dir.resolve() / "mlflow.db").as_posix()
    uri = f"sqlite:///{db_path}"
    mlflow.set_tracking_uri(uri)
    return uri


def log_cv_run(
    experiment_name: str,
    run_name: str,
    feature_set: str,
    cv_result: CVResult,
    params: dict[str, Any] | None = None,
    extra_metrics: dict[str, float] | None = None,
    mlruns_dir: Path = DEFAULT_MLRUNS_DIR,
) -> str:
    """Log CV summary metrics, params, feature set, and git commit to MLflow."""
    configure_mlflow(mlruns_dir)
    mlflow.set_experiment(experiment_name)

    with mlflow.start_run(run_name=run_name) as run:
        mlflow.set_tag("git_commit", get_git_commit())
        mlflow.set_tag("feature_set", feature_set)

        logged_params: dict[str, Any] = {"feature_set": feature_set}
        if params:
            logged_params.update(params)
        mlflow.log_params({k: str(v)[:250] for k, v in logged_params.items()})

        metrics: dict[str, float] = {}
        for metric_name, (mean_val, std_val) in cv_result.summary.items():
            metrics[f"{metric_name}_mean"] = mean_val
            metrics[f"{metric_name}_std"] = std_val
        if extra_metrics:
            metrics.update(extra_metrics)
        mlflow.log_metrics(metrics)

        return str(run.info.run_id)
