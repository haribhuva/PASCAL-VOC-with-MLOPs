"""Finds and stores models on disk.

models/base/<name>/        pretrained COCO models
models/trained/<version>/  our models; the version starts with a UTC time, so names sort by age

A servable folder holds model.onnx and metadata.json. Trained folders are renamed into place
only when complete, so a failed or half-finished release is never picked up.
"""

import json
import shutil
from pathlib import Path

MODEL_FILE = "model.onnx"
METADATA_FILE = "metadata.json"
REFERENCE_FILE = "reference.jsonl"  # how the model behaved on the val photos


def _is_servable(path: Path) -> bool:
    return (
        not path.name.startswith(".")
        and (path / MODEL_FILE).is_file()
        and (path / METADATA_FILE).is_file()
    )


def candidates(models_dir: Path, base_model: str, pinned: str | None = None) -> list[Path]:
    """Model folders to try, best choice first: newest trained model, then the base model."""
    if pinned:
        paths = [models_dir / "trained" / pinned]
    else:
        trained = models_dir / "trained"
        paths = sorted(trained.iterdir(), reverse=True) if trained.is_dir() else []
        paths.append(models_dir / "base" / base_model)
    return [path for path in paths if _is_servable(path)]


def read_metadata(path: Path) -> dict:
    return json.loads((path / METADATA_FILE).read_text())


def write_metadata(path: Path, metadata: dict) -> None:
    temporary = path / f".{METADATA_FILE}"
    temporary.write_text(json.dumps(metadata, indent=2) + "\n")
    temporary.replace(path / METADATA_FILE)


def read_reference(path: Path) -> list[dict]:
    file = path / REFERENCE_FILE
    return [json.loads(line) for line in file.read_text().splitlines()] if file.is_file() else []


def write_reference(path: Path, records: list[dict]) -> None:
    (path / REFERENCE_FILE).write_text("".join(json.dumps(r) + "\n" for r in records))


def publish(models_dir: Path, exported: Path, weights: Path, metadata: dict) -> Path:
    """Add the model in the `exported` folder to the trained models, in one atomic step."""
    trained = models_dir / "trained"
    target = trained / metadata["version"]
    if target.exists():
        raise FileExistsError(target)
    staging = trained / f".{metadata['version']}"
    shutil.rmtree(staging, ignore_errors=True)
    staging.mkdir(parents=True)
    for name in (MODEL_FILE, REFERENCE_FILE):
        shutil.copyfile(exported / name, staging / name)
    shutil.copyfile(weights, staging / "best.pt")
    write_metadata(staging, metadata)
    return staging.rename(target)
