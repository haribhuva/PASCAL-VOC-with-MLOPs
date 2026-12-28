import json

import cv2
import numpy as np
import pytest
from fastapi.testclient import TestClient

from app import main
from app.inference.manager import ModelManager


@pytest.fixture
def client(models_dir, monkeypatch):
    monkeypatch.setattr(main, "ModelManager", lambda: ModelManager(models_dir, "yolo26n", None, 60))
    with TestClient(main.app) as client:
        yield client


@pytest.fixture
def photo():
    return cv2.imencode(".jpg", np.zeros((60, 80, 3), np.uint8))[1].tobytes()


def test_predict(add_model, photo, request):
    add_model("base/yolo26n")
    client = request.getfixturevalue("client")
    assert client.get("/health").json() == {"status": "ok", "model_version": "yolo26n"}

    response = client.post("/predict", files={"file": photo})
    assert response.status_code == 200
    body = response.json()
    assert (body["width"], body["height"]) == (80, 60)
    assert body["detections"] == [{"name": "aeroplane", "confidence": 0.9, "box": [1, 2, 30, 40]}]


def test_bad_requests(add_model, photo, request, monkeypatch):
    add_model("base/yolo26n")
    client = request.getfixturevalue("client")
    assert client.post("/predict", files={"file": b"text"}).status_code == 400
    assert client.post("/predict").status_code == 422
    assert client.post("/predict?confidence=2", files={"file": photo}).status_code == 422
    monkeypatch.setattr("app.api.routes.MAX_UPLOAD_BYTES", 10)
    assert client.post("/predict", files={"file": photo}).status_code == 413


def test_without_a_model_the_service_reports_not_ready(client, photo):
    assert client.get("/health").status_code == 503
    assert client.post("/predict", files={"file": photo}).status_code == 503


def test_every_prediction_is_recorded(add_model, photo, request, tmp_path):
    add_model("base/yolo26n")
    client = request.getfixturevalue("client")
    client.post("/predict?confidence=0.95", files={"file": photo})
    assert client.get("/drift").json()["waiting"] == 1
    line = json.loads((tmp_path / "live/predictions/yolo26n.jsonl").read_text())
    # Logged at the fixed limit, even though the caller asked for 0.95 and got nothing
    assert line["classes"] == {"aeroplane": 1}


def test_web_page(add_model, request):
    add_model("base/yolo26n")
    assert "What's in your photo?" in request.getfixturevalue("client").get("/").text


def test_choosing_another_model(add_model, photo, request):
    add_model("base/yolo26m")
    add_model("base/yolo26n")
    client = request.getfixturevalue("client")
    models = client.get("/models").json()
    assert [(m["version"], m["current"]) for m in models] == [("yolo26n", True), ("yolo26m", False)]
    assert models[1]["metrics"] == {"map50_95": 0.6}

    def used(query):
        return client.post(f"/predict?{query}", files={"file": photo})

    assert used("model=yolo26m").json()["model_version"] == "yolo26m"
    assert used("model=../../etc").status_code == 404
    used("closer=true")
    assert client.get("/drift").json()["waiting"] == 0  # neither of these counts for drift
    used("")
    assert client.get("/drift").json()["waiting"] == 1


def test_every_test_is_saved_with_its_result(add_model, photo, request, tmp_path):
    add_model("base/yolo26n")
    answer = request.getfixturevalue("client").post("/predict?closer=true", files={"file": photo})
    (folder,) = (tmp_path / "tests").iterdir()
    assert (folder / "photo.jpg").read_bytes() == photo
    saved = json.loads((folder / "result.json").read_text())
    assert saved["closer"] is True
    assert saved["detections"] == answer.json()["detections"]
