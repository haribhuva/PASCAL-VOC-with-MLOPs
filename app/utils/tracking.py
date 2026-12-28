"""MLflow runs that say exactly which code and data they used."""

import os
import subprocess
from pathlib import Path

import mlflow
import yaml

EXPERIMENT = "pascal-voc"
DRIFT_EXPERIMENT = "pascal-voc-drift"
TESTS_EXPERIMENT = "pascal-voc-tests"
MODEL_NAME = "pascal-voc-detector"  # in the MLflow model registry
LOCK_FILE = Path("configs/dvc.lock")


def connect(experiment: str) -> None:
    # Set MLFLOW_TRACKING_URI to log to a shared server, for example from Colab
    mlflow.set_tracking_uri(os.getenv("MLFLOW_TRACKING_URI") or "sqlite:///mlflow.db")
    mlflow.set_experiment(experiment)


def _git(*args: str) -> str:
    result = subprocess.run(["git", *args], capture_output=True, text=True, check=False)
    return result.stdout.strip()


def data_version() -> str:
    """The DVC hash of the prepared data."""
    if not LOCK_FILE.is_file():
        return "unknown"
    stages = yaml.safe_load(LOCK_FILE.read_text())["stages"]
    return stages["prepare"]["outs"][0]["md5"]


def tag_code_and_data() -> None:
    changes = _git("diff", "HEAD")
    mlflow.set_tags(
        {
            "git_commit": _git("rev-parse", "HEAD") or "unknown",
            "git_uncommitted": bool(changes),
            "data_version": data_version(),
        }
    )
    if changes:  # keep them, so the run can still be repeated
        mlflow.log_text(changes, "uncommitted.diff")
