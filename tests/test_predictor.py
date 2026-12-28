import cv2
import numpy as np
import pytest

from app.core.exception import InvalidImageError
from app.inference.predictor import Detector, decode_image, letterbox, tile_corners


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


@pytest.mark.parametrize("width, height", [(656, 784), (6000, 4000), (3, 900), (1, 1)])
def test_tiles_cover_the_whole_photo(width, height):
    side, corners = tile_corners(width, height, 5)
    seen = np.zeros((height, width), bool)
    for x, y in corners:
        assert x >= 0 and y >= 0
        seen[y : y + side, x : x + side] = True
    assert seen.all()
    assert len(corners) <= 49


def test_looking_closer_reports_each_object_once():
    """The fake model finds bright rectangles, but only in tiles, as with tiny objects."""
    image = np.zeros((400, 400, 3), np.uint8)
    image[150:170, 150:165] = 255
    image[390:400, 0:12] = 255  # in the corner of the photo

    class Fake(Detector):
        def __init__(self):
            pass

        def predict(self, image, confidence=0.25):
            if image.shape[0] == 400:
                return np.empty((0, 4)), np.empty(0), np.empty(0, int)
            count, _, stats, _ = cv2.connectedComponentsWithStats((image[..., 0] > 0).astype("u1"))
            x, y, w, h = stats[1:, :4].T
            return (
                np.stack([x, y, x + w, y + h], 1).astype(float),
                np.full(count - 1, 0.5),
                np.zeros(count - 1, int),
            )

    boxes, _, _ = Fake().predict_closer(image)
    assert sorted(boxes.tolist()) == [[0, 390, 12, 400], [150, 150, 165, 170]]
