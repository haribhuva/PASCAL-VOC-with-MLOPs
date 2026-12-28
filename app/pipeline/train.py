"""Fine-tune a base model. Settings come from configs/params.yaml, results go to MLflow."""

import sys
from pathlib import Path

import mlflow
import torch
from ultralytics import YOLO

from app.core.constants import MODELS_DIR
from app.utils.config import DATA_FILE, load_params
from app.utils.tracking import EXPERIMENT, connect, tag_code_and_data

TRAIN_DIR = Path("runs/train")
RUN_ID_FILE = TRAIN_DIR / "mlflow_run_id.txt"


def main() -> None:
    params = load_params("train")
    config = {f"config/{key}": value for key, value in params.items()}
    name = params.pop("model")
    if not params.pop("allow_cpu") and not torch.cuda.is_available():
        sys.exit("No GPU found. Train on Colab or Kaggle, or set train.allow_cpu: true for a test.")

    connect(EXPERIMENT)
    with mlflow.start_run(run_name=name) as run:
        tag_code_and_data()
        mlflow.log_params(config)  # before training, so failed runs have them too
        # Ultralytics logs its settings, scores and result files to the active run
        YOLO(MODELS_DIR / "base" / name / f"{name}.pt").train(
            data=str(DATA_FILE),
            project=str(TRAIN_DIR.parent.resolve()),
            name=TRAIN_DIR.name,
            exist_ok=True,
            **params,
        )
        RUN_ID_FILE.write_text(run.info.run_id)


if __name__ == "__main__":
    main()
