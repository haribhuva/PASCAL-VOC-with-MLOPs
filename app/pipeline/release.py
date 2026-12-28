"""Turn weights into a model the API can serve: export to ONNX, score it, then publish it.

python -m app.pipeline.release                      the model from the last training run
python -m app.pipeline.release --weights best.pt    a model trained elsewhere, e.g. on Colab
python -m app.pipeline.release --base yolo26n       a pretrained base model
"""

import argparse
import json
import shutil
import tempfile
from datetime import UTC, datetime
from pathlib import Path

from app.core.constants import BASE_MODEL, MODELS_DIR
from app.inference.predictor import Detector
from app.inference.registry import (
    MODEL_FILE,
    REFERENCE_FILE,
    candidates,
    publish,
    read_metadata,
    write_metadata,
    write_reference,
)
from app.pipeline.evaluate import evaluate
from app.pipeline.upgrade import upgrade
from app.utils.config import load_class_names, load_params

TRAINED_WEIGHTS = Path("runs/train/weights/best.pt")
REPORT = Path("reports/release.json")
COCO_TO_VOC = {
    "airplane": "aeroplane",
    "motorcycle": "motorbike",
    "couch": "sofa",
    "tv": "tvmonitor",
    "dining table": "diningtable",
    "potted plant": "pottedplant",
}


def voc_classes(model_names: dict[int, str], names: list[str]) -> dict[int, str]:
    """Keep the model's classes that VOC has, under their VOC names."""
    renamed = {i: COCO_TO_VOC.get(name, name) for i, name in model_names.items()}
    kept = {i: name for i, name in renamed.items() if name in names}
    if missing := set(names) - set(kept.values()):
        raise ValueError(f"The model does not know these classes: {sorted(missing)}")
    return kept


def export(weights: Path, folder: Path, version: str, names: list[str]) -> dict:
    """Write model.onnx and metadata.json to `folder`."""
    from ultralytics import YOLO

    params = load_params("export")
    # Ultralytics writes next to the weights, so export from a copy
    copy = shutil.copyfile(weights, folder / "weights.pt")
    model = YOLO(copy)
    exported = model.export(format="onnx", dynamic=True, simplify=True, device="cpu", **params)
    Path(exported).replace(folder / MODEL_FILE)
    metadata = {
        "version": version,
        "created_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "image_size": params["imgsz"],
        "num_outputs": len(model.names),
        "names": voc_classes(model.names, names),
    }
    write_metadata(folder, metadata)
    return metadata


def rejection_reasons(new: dict, current: dict, limits: dict) -> list[str]:
    reasons = []
    gain = new["map50_95"] - current["map50_95"]
    if gain < limits["min_gain"]:
        reasons.append(f"mAP50-95 changed by {gain:+.4f}, needs at least +{limits['min_gain']}")
    for name, old_ap in current["ap_per_class"].items():
        drop = old_ap - new["ap_per_class"].get(name, 0)
        if drop > limits["max_class_drop"]:
            reasons.append(f"{name} lost {drop:.4f} AP")
    if new["latency_ms"] > limits["max_latency_ms"]:
        reasons.append(f"{new['latency_ms']} ms per photo is over {limits['max_latency_ms']} ms")
    return reasons


def log_to_mlflow(name: str, run_id: str | None, report: dict) -> str:
    """Add the result to its training run, or start a run if the model was trained elsewhere."""
    import mlflow

    from app.pipeline.track import write_experiments
    from app.utils.tracking import EXPERIMENT, connect, tag_code_and_data

    connect(EXPERIMENT)
    with mlflow.start_run(run_id=run_id, run_name=None if run_id else name) as run:
        if run_id is None:
            tag_code_and_data()
        metrics = report["metrics"]
        values = {k: v for k, v in metrics.items() if isinstance(v, int | float)}
        mlflow.log_metrics({f"release/{k}": v for k, v in values.items()})
        mlflow.log_metrics({f"ap/{k}": v for k, v in metrics["ap_per_class"].items()})
        mlflow.set_tags({"version": report["version"], "released": report["released"]})
        mlflow.log_dict(report, "release.json")
    write_experiments()
    return run.info.run_id


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--weights", type=Path, default=TRAINED_WEIGHTS)
    source.add_argument("--base", metavar="NAME")
    args = parser.parse_args()

    names = load_class_names()
    base_dir = MODELS_DIR / "base" / args.base if args.base else None
    weights = base_dir / f"{args.base}.pt" if base_dir else args.weights
    version = f"base-{args.base}" if base_dir else f"{datetime.now(UTC):%Y%m%dT%H%M%SZ}"

    with tempfile.TemporaryDirectory() as temporary:
        folder = Path(temporary)
        metadata = export(weights, folder, version, names)
        data_dir = Path(load_params("prepare")["out_dir"])
        metrics, records = evaluate(Detector(folder), data_dir, "val", names)
        metadata["metrics"] = metrics
        write_reference(folder, records)
        print(json.dumps(metrics, indent=2))

        if base_dir:
            for name in (MODEL_FILE, REFERENCE_FILE):
                shutil.copyfile(folder / name, base_dir / name)
            write_metadata(base_dir, metadata)
            report = {"version": version, "released": True, "metrics": metrics}
            log_to_mlflow(version, None, report)
            print(f"Base model ready: {base_dir}")
            return

        current = next(iter(candidates(MODELS_DIR, BASE_MODEL)), None)
        if current is None:
            raise SystemExit(f"Nothing to compare with. First run: --base {BASE_MODEL}")
        baseline = read_metadata(current)
        reasons = rejection_reasons(metrics, baseline["metrics"], load_params("release"))
        run_id_file = weights.parent.parent / "mlflow_run_id.txt"
        if run_id_file.is_file():
            metadata["mlflow_run_id"] = run_id_file.read_text().strip()
        if not reasons:
            publish(MODELS_DIR, folder, weights, metadata)

    report = {
        "version": version,
        "released": not reasons,
        "compared_with": baseline["version"],
        "reasons": reasons,
        "metrics": metrics,
    }
    REPORT.parent.mkdir(exist_ok=True)
    REPORT.write_text(json.dumps(report, indent=2) + "\n")
    log_to_mlflow(weights.stem, metadata.get("mlflow_run_id"), report)
    if reasons:
        print(f"Not released, {baseline['version']} stays in use:", *reasons, sep="\n- ")
    else:
        print(f"Released {version}")
        upgrade(version)


if __name__ == "__main__":
    main()
