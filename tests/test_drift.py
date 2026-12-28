import json

import numpy as np

from app.inference.registry import write_reference
from app.monitoring.drift import compare, describe
from app.monitoring.recorder import Recorder


def records(count, brightness=120, name="dog", seed=0):
    values = np.random.default_rng(seed).normal(brightness, 20, count)
    return [
        {"brightness": v, "contrast": 50, "objects": 1, "confidence": 0.8, "classes": {name: 1}}
        for v in values
    ]


def test_same_kind_of_photos_is_not_drift():
    assert max(compare(records(500), records(200, seed=1)).values()) < 0.25


def test_dark_photos_and_new_classes_are_drift():
    scores = compare(records(500), records(200, brightness=60, name="cat", seed=1))
    assert scores["brightness"] > 0.25
    assert scores["classes"] > 0.25
    assert scores["confidence"] < 0.25


def test_no_objects_at_all_is_drift():
    empty = [{**r, "objects": 0, "confidence": None, "classes": {}} for r in records(200)]
    mixed = [{**r, "objects": i % 5 + 1} for i, r in enumerate(records(500))]
    assert compare(mixed, empty)["objects"] > 0.25


def test_describe_without_objects():
    assert describe(np.zeros((9, 9, 3), np.uint8), [], [])["confidence"] is None


def test_windows_continue_after_a_restart(tmp_path):
    write_reference(tmp_path, records(500))

    def recorder():
        return Recorder(tmp_path, "v1", folder=tmp_path / "live", window=50, limit=0.25)

    dark = records(120, brightness=40)
    first = recorder()
    for record in dark[:70]:
        first.add(record)
    second = recorder()
    assert (second.status()["waiting"], second.status()["latest"]["window"]) == (20, 1)
    for record in dark[70:]:
        second.add(record)

    reports = sorted((tmp_path / "live/drift").iterdir())
    assert [p.name for p in reports] == ["v1-00001.json", "v1-00002.json"]
    assert json.loads(reports[1].read_text())["drifted"] == ["brightness"]
    assert second.status()["waiting"] == 20
