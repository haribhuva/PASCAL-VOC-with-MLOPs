"""Finds and stores models on disk.

models/base/<name>/        pretrained COCO models
models/trained/<version>/  our models; the version starts with a UTC time, so names sort by age
models/active.txt          the model chosen by the last upgrade, e.g. base/yolo26m

A servable folder holds model.onnx and metadata.json. Trained folders are renamed into place
only when complete, so a failed or half-finished release is never picked up.
"""

import json
import shutil
from pathlib import Path

MODEL_FILE = "model.onnx"
METADATA_FILE = "metadata.json"
ACTIVE_FILE = "active.txt"
REFERENCE_FILE = "reference.jsonl"  # how the model behaved on the val photos


def _is_servable(path: Path) -> bool:
    return (
        not path.name.startswith(".")
        and (path / MODEL_FILE).is_file()
        and (path / METADATA_FILE).is_file()
    )


def candidates(models_dir: Path, base_model: str, pinned: str | None = None) -> list[Path]:
    """Model folders to try, best first: the last upgrade, newest trained model, base model."""
    if pinned:
        paths = [models_dir / "trained" / pinned]
    else:
        trained = models_dir / "trained"
        paths = sorted(trained.iterdir(), reverse=True) if trained.is_dir() else []
        paths.append(models_dir / "base" / base_model)
        active = models_dir / ACTIVE_FILE
        if active.is_file():
            paths.insert(0, models_dir / active.read_text().strip())
        paths = list(dict.fromkeys(paths))
    return [path for path in paths if _is_servable(path)]


def find(models_dir: Path, version: str) -> Path:
    """The folder of a model, by its version."""
    folders = [*base_models(models_dir), *(models_dir / "trained").glob("*")]
    for path in folders:
        if _is_servable(path) and read_metadata(path)["version"] == version:
            return path
    known = ", ".join(sorted(read_metadata(p)["version"] for p in folders if _is_servable(p)))
    raise LookupError(f"There is no model called {version}. Choose one of: {known}")


def activate(models_dir: Path, path: Path) -> None:
    """Make the API use this model. A running API notices by itself."""
    temporary = models_dir / f".{ACTIVE_FILE}"
    temporary.write_text(f"{path.relative_to(models_dir)}\n")
    temporary.replace(models_dir / ACTIVE_FILE)


def base_models(models_dir: Path) -> list[Path]:
    folder = models_dir / "base"
    return (
        [path for path in sorted(folder.iterdir()) if _is_servable(path)] if folder.is_dir() else []
    )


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
