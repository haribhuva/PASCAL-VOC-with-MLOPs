import pytest

from app.core.exception import ModelNotReadyError
from app.inference.manager import ModelManager
from app.inference.registry import activate, candidates, find, publish, read_metadata


def manager(models_dir, pinned=None):
    return ModelManager(models_dir, "yolo26n", pinned, refresh_seconds=60)


def test_base_model_is_used_until_a_trained_one_exists(models_dir, add_model):
    add_model("base/yolo26n")
    models = manager(models_dir)
    models.refresh()
    assert models.detector.version == "yolo26n"

    add_model("trained/20260101T000000Z")
    add_model("trained/20260201T000000Z")
    models.refresh()
    assert models.detector.version == "20260201T000000Z"


def test_broken_newest_model_falls_back_to_the_previous_one(models_dir, add_model):
    add_model("trained/20260101T000000Z")
    add_model("trained/20260201T000000Z", content="broken")
    models = manager(models_dir)
    models.refresh()
    assert models.detector.version == "20260101T000000Z"


def test_pinned_version_wins(models_dir, add_model):
    add_model("trained/20260101T000000Z")
    add_model("trained/20260201T000000Z")
    models = manager(models_dir, pinned="20260101T000000Z")
    models.refresh()
    assert models.detector.version == "20260101T000000Z"


def test_unfinished_models_are_ignored(models_dir, add_model):
    add_model("trained/.20260101T000000Z")
    (models_dir / "trained/20260201T000000Z").mkdir()
    assert candidates(models_dir, "yolo26n") == []
    models = manager(models_dir)
    models.refresh()
    with pytest.raises(ModelNotReadyError):
        _ = models.detector


def test_publish_creates_a_complete_model(models_dir, tmp_path):
    for name in ("model.onnx", "reference.jsonl", "m.pt"):
        (tmp_path / name).write_text(name)
    path = publish(models_dir, tmp_path, tmp_path / "m.pt", {"version": "v1"})
    assert candidates(models_dir, "yolo26n") == [path]
    assert read_metadata(path) == {"version": "v1"}
    assert (path / "best.pt").read_text() == "m.pt"
    assert (path / "reference.jsonl").is_file()


def test_upgrade_and_going_back(models_dir, add_model):
    add_model("base/yolo26n")
    add_model("base/yolo26m")
    add_model("trained/20260101T000000Z")
    models = manager(models_dir)
    for version in ("yolo26m", "20260101T000000Z", "yolo26n"):
        activate(models_dir, find(models_dir, version))
        models.refresh()
        assert models.detector.version == version
    with pytest.raises(LookupError, match="yolo26m"):
        find(models_dir, "unknown")
