import cv2
import numpy as np
import pytest

from app.core.exception import InvalidImageError
from app.inference.predictor import decode_image, letterbox


@pytest.mark.parametrize("height, width", [(375, 500), (500, 375), (2000, 3000), (10, 900), (1, 1)])
def test_letterbox_fits_the_model(height, width):
    padded, scale, left, top = letterbox(np.zeros((height, width, 3), np.uint8), 640)
    padded_h, padded_w = padded.shape[:2]
    assert padded_h % 32 == padded_w % 32 == 0
    assert max(padded_h, padded_w) == 640
    # The photo's far corner lands inside the padded image
    assert left + width * scale <= padded_w + 1
    assert top + height * scale <= padded_h + 1


def test_photo_shape_is_kept_to_save_work():
    padded, *_ = letterbox(np.zeros((375, 500, 3), np.uint8), 640)
    assert padded.shape == (480, 640, 3)


def test_decode_reads_an_image():
    data = cv2.imencode(".png", np.zeros((4, 6, 3), np.uint8))[1].tobytes()
    assert decode_image(data).shape == (4, 6, 3)


@pytest.mark.parametrize("data", [b"", b"not an image"])
def test_decode_rejects_other_files(data):
    with pytest.raises(InvalidImageError):
        decode_image(data)
