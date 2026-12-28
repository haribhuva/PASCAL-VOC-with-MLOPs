import numpy as np
import pytest

from app.pipeline.evaluate import box_iou, match
from app.pipeline.release import rejection_reasons
from app.pipeline.validate import label_error

LIMITS = {"min_gain": 0.01, "max_class_drop": 0.05, "max_latency_ms": 300}


def score(map50_95=0.6, dog=0.6, latency_ms=20):
    return {"map50_95": map50_95, "ap_per_class": {"dog": dog}, "latency_ms": latency_ms}


def test_iou():
    boxes = np.array([[0, 0, 10, 10], [20, 20, 30, 30], [0, 0, 10, 5]], float)
    assert box_iou(boxes[:1], boxes)[0] == pytest.approx([1, 0, 0.5])


def test_a_duplicate_box_counts_as_wrong():
    correct = match(np.array([[0.7, 0.9]]))  # one real object, two predictions
    assert correct[:, 0].tolist() == [False, True]
    assert correct[1].sum() == 9  # right from 0.50 up to 0.90


@pytest.mark.parametrize(
    "new, released",
    [
        (score(0.62), True),
        (score(0.605), False),  # too small a gain
        (score(0.62, dog=0.5), False),  # one class got much worse
        (score(0.62, latency_ms=400), False),  # too slow
    ],
)
def test_release_rules(new, released):
    assert (not rejection_reasons(new, score(), LIMITS)) == released


@pytest.mark.parametrize(
    "line, ok",
    [
        ("0 0.5 0.5 1 1", True),
        ("20 0.5 0.5 1 1", False),
        ("0 0.9 0.5 0.5 0.5", False),
        ("0 0.5 0.5 0 1", False),
        ("0 0.5 0.5 1", False),
        ("0 x 0.5 1 1", False),
        ("0 nan 0.5 1 1", False),
    ],
)
def test_label_check(line, ok):
    assert (label_error(line, 20) is None) == ok
