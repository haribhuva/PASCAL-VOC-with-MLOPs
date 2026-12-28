import pytest

from app.utils.voc import voc_box_to_yolo


def test_full_image_box():
    assert voc_box_to_yolo((1, 1, 500, 375), 500, 375) == (0.5, 0.5, 1.0, 1.0)


def test_box_outside_image_is_rejected():
    with pytest.raises(ValueError):
        voc_box_to_yolo((1, 1, 501, 375), 500, 375)
