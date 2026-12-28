import json
from functools import partial

import numpy as np
import pytest

from app.inference.registry import METADATA_FILE, MODEL_FILE
from app.monitoring.recorder import Recorder
from app.monitoring.tests_store import save_test


class FakeDetector:
    """Stands in for the real model. A folder whose model file says 'broken' fails to load."""

    names = {0: "aeroplane"}

    def __init__(self, path, threads=0):
        if (path / MODEL_FILE).read_text() == "broken":
            raise RuntimeError("broken model")
        self.version = path.name

    def predict(self, image, confidence=0.25):
        return np.array([[1.0, 2.0, 30.0, 40.0]]), np.array([0.9]), np.array([0])

    predict_closer = predict


@pytest.fixture
def models_dir(tmp_path):
    return tmp_path / "models"


@pytest.fixture
def add_model(models_dir):
    def add(folder: str, content: str = "ok"):
        path = models_dir / folder
        path.mkdir(parents=True)
        (path / MODEL_FILE).write_text(content)
        metadata = {"version": path.name, "metrics": {"map50_95": 0.6}}
        (path / METADATA_FILE).write_text(json.dumps(metadata))
        return path

    return add


@pytest.fixture(autouse=True)
def fake_detector(monkeypatch, tmp_path):
    monkeypatch.setattr(
        "app.inference.manager.Recorder", partial(Recorder, folder=tmp_path / "live")
    )
    monkeypatch.setattr("app.inference.manager.Detector", FakeDetector)
    monkeypatch.setattr("app.api.routes.save_test", partial(save_test, folder=tmp_path / "tests"))
