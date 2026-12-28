"""Save everything: tests and drift charts to MLflow, prediction logs to DVC, tables for Git.

python -m app.pipeline.track
"""

import csv
import json
import shutil
import subprocess
import sys
from pathlib import Path

import cv2
import mlflow

from app.core.constants import MONITOR_CONFIDENCE, MONITORING_DIR, TESTS_DIR
from app.utils.tracking import DRIFT_EXPERIMENT, EXPERIMENT, TESTS_EXPERIMENT, connect

EXPERIMENTS_TABLE = Path("reports/experiments.csv")
DRIFT_TABLE = Path("reports/drift.csv")
HISTORY_DIR = Path("monitoring/history")
SETTINGS = ("model", "epochs", "imgsz", "batch", "freeze", "fraction", "seed")


def write_table(path: Path, rows: list[dict]) -> None:
    if not rows:
        return
    path.parent.mkdir(exist_ok=True)
    with path.open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def write_experiments() -> None:
    connect(EXPERIMENT)
    rows = []
    for run in mlflow.search_runs(
        experiment_names=[EXPERIMENT], order_by=["start_time ASC"], output_format="list"
    ):
        tags, params, metrics = run.data.tags, run.data.params, run.data.metrics
        rows.append(
            {
                "run_id": run.info.run_id,
                "name": run.info.run_name,
                "status": run.info.status,
                "version": tags.get("version", ""),
                "released": tags.get("released", ""),
                "map50_95": metrics.get("release/map50_95", ""),
                "map50": metrics.get("release/map50", ""),
                "latency_ms": metrics.get("release/latency_ms", ""),
                **{key: params.get(f"config/{key}", "") for key in SETTINGS},
                "git_commit": tags.get("git_commit", "")[:7],
                "git_uncommitted": tags.get("git_uncommitted", ""),
                "data_version": tags.get("data_version", "")[:7],
            }
        )
    write_table(EXPERIMENTS_TABLE, rows)
    print(f"{len(rows)} experiments -> {EXPERIMENTS_TABLE}")


def sync_drift(folder: Path = MONITORING_DIR) -> None:
    """One MLflow run per model version, one step per window."""
    reports = [json.loads(path.read_text()) for path in sorted((folder / "drift").glob("*.json"))]
    connect(DRIFT_EXPERIMENT)
    client, new = mlflow.MlflowClient(), 0
    for version in sorted({report["version"] for report in reports}):
        runs = mlflow.search_runs(
            experiment_names=[DRIFT_EXPERIMENT],
            filter_string=f"tags.version = '{version}'",
            output_format="list",
        )
        run_id = runs[0].info.run_id if runs else None
        done = {m.step for m in client.get_metric_history(run_id, "drifted")} if run_id else set()
        with mlflow.start_run(run_id=run_id, run_name=None if run_id else version):
            mlflow.set_tag("version", version)
            for report in reports:
                if report["version"] != version or report["window"] in done:
                    continue
                values = {f"psi/{name}": value for name, value in report["psi"].items()}
                # `drifted` goes last: it marks the window as completely copied
                mlflow.log_metrics(values, step=report["window"])
                mlflow.log_metric("drifted", len(report["drifted"]), step=report["window"])
                new += 1
    rows = [
        {
            **{key: report[key] for key in ("time", "version", "window", "predictions")},
            "drifted": " ".join(report["drifted"]),
            **report["psi"],
        }
        for report in sorted(reports, key=lambda r: r["time"])
    ]
    write_table(DRIFT_TABLE, rows)
    bad = sum(bool(report["drifted"]) for report in reports)
    print(f"{len(reports)} drift checks ({new} new), {bad} with drift -> {DRIFT_TABLE}")


def draw(photo: Path, result: dict):
    """The photo with its boxes, or None if it can't be read."""
    image = cv2.imread(str(photo))
    if image is None:
        return None
    for found in result["detections"]:
        if found["confidence"] < MONITOR_CONFIDENCE:
            continue
        x1, y1, x2, y2 = map(round, found["box"])
        cv2.rectangle(image, (x1, y1), (x2, y2), (148, 79, 236), 2)
        label = f"{found['name']} {found['confidence']:.0%}"
        cv2.putText(
            image, label, (x1, max(12, y1 - 5)), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 0), 3
        )
        cv2.putText(
            image, label, (x1, max(12, y1 - 5)), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1
        )
    return image


def sync_tests(folder: Path = TESTS_DIR) -> None:
    """One MLflow run per tested photo, with the photo, the drawn boxes and the full result."""
    connect(TESTS_EXPERIMENT)
    runs = mlflow.search_runs(
        experiment_names=[TESTS_EXPERIMENT], max_results=50_000, output_format="list"
    )
    done = {run.info.run_name for run in runs if run.info.status == "FINISHED"}
    tests = sorted(p for p in folder.glob("[!.]*") if (p / "result.json").is_file())
    new = [path for path in tests if path.name not in done]
    for path in new:
        result = json.loads((path / "result.json").read_text())
        sure = [d for d in result["detections"] if d["confidence"] >= MONITOR_CONFIDENCE]
        with mlflow.start_run(run_name=path.name):
            mlflow.log_params({key: result[key] for key in ("model_version", "closer")})
            mlflow.log_metrics({"objects": len(sure), "inference_ms": result["inference_ms"]})
            mlflow.log_artifacts(str(path))
            image = draw(next(path.glob("photo.*")), result)
            if image is not None:
                mlflow.log_image(image[..., ::-1], "boxes.jpg")
    print(f"{len(tests)} tests ({len(new)} new) -> MLflow")


def snapshot_logs(live: Path = MONITORING_DIR, history: Path = HISTORY_DIR) -> None:
    """Copy the live logs and let DVC store the copy.

    DVC must not store the live files: a prediction logged at that moment would damage them.
    """
    if not live.is_dir():
        return
    # Delete first: DVC may have linked the old copy to its storage, so never write into it
    shutil.rmtree(history, ignore_errors=True)
    shutil.copytree(live, history)
    subprocess.run([sys.executable, "-m", "dvc", "add", "--quiet", str(history)], check=True)
    print(f"Prediction logs -> {history}.dvc")


if __name__ == "__main__":
    write_experiments()
    sync_drift()
    sync_tests()
    snapshot_logs()
