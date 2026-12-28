from pathlib import Path

import yaml

PARAMS_FILE = Path("configs/params.yaml")
DATA_FILE = Path("configs/data.yaml")


def load_params(section: str) -> dict:
    return yaml.safe_load(PARAMS_FILE.read_text())[section]


def load_class_names() -> list[str]:
    return yaml.safe_load(DATA_FILE.read_text())["names"]
