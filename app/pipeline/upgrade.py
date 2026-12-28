"""Choose the model that the API uses, and record it as a version in the MLflow model registry.

python -m app.pipeline.upgrade                list the models
python -m app.pipeline.upgrade base-yolo26m   use this one (also how you go back to an older one)
"""

import sys
from datetime import UTC, datetime
from pathlib import Path

from app.core.constants import BASE_MODEL, MODELS_DIR
from app.inference.registry import (
    METADATA_FILE,
    MODEL_FILE,
    REFERENCE_FILE,
    activate,
    base_models,
    candidates,
    find,
    read_metadata,
)

ALIAS = "in-use"


def register(path: Path, metadata: dict) -> str:
    """Return the registry version of this model, creating it the first time."""
    import mlflow
    from mlflow.exceptions import MlflowException

    from app.utils.tracking import EXPERIMENT, MODEL_NAME, connect

    connect(EXPERIMENT)
    client, version = mlflow.MlflowClient(), metadata["version"]
    try:
        client.get_registered_model(MODEL_NAME)
    except MlflowException:
        client.create_registered_model(MODEL_NAME, description="Finds the 20 PASCAL VOC classes")
    for known in client.search_model_versions(f"name = '{MODEL_NAME}'"):
        if known.tags.get("version") == version and known.tags.get("created_at") == metadata.get(
            "created_at"
        ):
            return known.version

    # Keep a copy of the model itself in the run that made it
    runs = mlflow.search_runs(
        experiment_names=[EXPERIMENT],
        filter_string=f"tags.version = '{version}'",
        max_results=1,
        output_format="list",
    )
    with mlflow.start_run(
        run_id=runs[0].info.run_id if runs else None, run_name=None if runs else version
    ) as run:
        for name in (MODEL_FILE, METADATA_FILE, REFERENCE_FILE):
            mlflow.log_artifact(str(path / name), "model")
        source = mlflow.get_artifact_uri("model")
    metrics = metadata["metrics"]
    tags = {key: str(metrics[key]) for key in ("map50_95", "map50", "latency_ms")}
    tags |= {"version": version, "created_at": metadata["created_at"]}
    return client.create_model_version(
        MODEL_NAME, source, run.info.run_id, tags=tags, description=f"Model {version}"
    ).version


def upgrade(version: str) -> None:
    import mlflow

    from app.utils.tracking import MODEL_NAME

    path = find(MODELS_DIR, version)
    number = register(path, read_metadata(path))
    activate(MODELS_DIR, path)
    client = mlflow.MlflowClient()
    client.set_registered_model_alias(MODEL_NAME, ALIAS, number)
    now = datetime.now(UTC).isoformat(timespec="seconds")
    client.set_model_version_tag(MODEL_NAME, number, "last_upgrade", now)
    print(f"Now in use: {version} (MLflow version {number}). The API switches within 30 seconds.")


def show_models() -> None:
    current = next(iter(candidates(MODELS_DIR, BASE_MODEL)), None)
    trained = {path for path in candidates(MODELS_DIR, BASE_MODEL) if path.parent.name == "trained"}
    for path in [*base_models(MODELS_DIR), *sorted(trained)]:
        metadata = read_metadata(path)
        mark = "*" if path == current else " "
        score, speed = (metadata["metrics"][key] for key in ("map50_95", "latency_ms"))
        print(f"{mark} {metadata['version']:20} mAP50-95 {score:.3f}  {speed:.0f} ms")


if __name__ == "__main__":
    if len(sys.argv) == 1:
        show_models()
    else:
        try:
            upgrade(sys.argv[1])
        except LookupError as error:
            sys.exit(str(error))
