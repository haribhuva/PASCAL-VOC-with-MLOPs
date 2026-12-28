"""Fast CPU inference with ONNX Runtime. Does not need PyTorch or Ultralytics."""

import os
from pathlib import Path

from app.core.constants import MAX_IMAGE_PIXELS

# OpenCV reads this once, at import: stops tiny files that unpack into huge images
os.environ.setdefault("OPENCV_IO_MAX_IMAGE_PIXELS", str(MAX_IMAGE_PIXELS))

import cv2  # noqa: E402
import numpy as np  # noqa: E402
import onnxruntime as ort  # noqa: E402

from app.core.exception import InvalidImageError  # noqa: E402
from app.inference.registry import MODEL_FILE, read_metadata  # noqa: E402

STRIDE = 32  # the model needs sides that divide by 32
CLOSER_PARTS = 5  # tiles per long side when looking closer
PAD_COLOUR = (114, 114, 114)  # same grey as in YOLO training

cv2.setNumThreads(1)  # leave the CPU cores to ONNX Runtime


def decode_image(data: bytes) -> np.ndarray:
    try:
        image = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR) if data else None
    except cv2.error as error:
        raise InvalidImageError("Image is too large or damaged") from error
    if image is None:
        raise InvalidImageError("File is not a readable image")
    return image


def letterbox(image: np.ndarray, size: int) -> tuple[np.ndarray, float, int, int]:
    """Resize so the long side equals `size`, then pad only up to the next multiple of 32.

    A 500x375 photo becomes 640x480 instead of 640x640: a quarter less work.
    """
    height, width = image.shape[:2]
    scale = size / max(height, width)
    new_w, new_h = max(1, round(width * scale)), max(1, round(height * scale))
    if (new_w, new_h) != (width, height):
        image = cv2.resize(image, (new_w, new_h), interpolation=cv2.INTER_LINEAR)
    pad_w, pad_h = -new_w % STRIDE, -new_h % STRIDE
    left, top = pad_w // 2, pad_h // 2
    if pad_w or pad_h:
        image = cv2.copyMakeBorder(
            image, top, pad_h - top, left, pad_w - left, cv2.BORDER_CONSTANT, value=PAD_COLOUR
        )
    return image, scale, left, top


def tile_corners(width: int, height: int, parts: int) -> tuple[int, list[tuple[int, int]]]:
    """Square tiles that cover the photo and overlap by a quarter. Returns their side and corners.

    The side depends on the photo, so a large photo never needs more tiles than a small one.
    """
    side = max(1, -(-max(width, height) // parts))
    step = max(1, side * 3 // 4)
    xs, ys = (
        sorted({min(start, max(0, length - side)) for start in range(0, length, step)})
        for length in (width, height)
    )
    return side, [(x, y) for y in ys for x in xs]


class Detector:
    def __init__(self, path: Path, threads: int = 0) -> None:
        metadata = read_metadata(path)
        self.version: str = metadata["version"]
        self.size: int = metadata["image_size"]
        # Output class number -> name. Classes that are not listed are ignored.
        self.names = {int(k): v for k, v in metadata["names"].items()}
        self._wanted = np.zeros(metadata["num_outputs"], dtype=bool)
        self._wanted[list(self.names)] = True

        options = ort.SessionOptions()
        options.intra_op_num_threads = threads
        self._session = ort.InferenceSession(
            path / MODEL_FILE, options, providers=["CPUExecutionProvider"]
        )
        self._input = self._session.get_inputs()[0].name
        self.predict(np.zeros((480, 640, 3), np.uint8))  # warm up, and prove the model works

    def predict(
        self, image: np.ndarray, confidence: float = 0.25
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Return boxes (x1, y1, x2, y2 in photo pixels), scores and class numbers."""
        padded, scale, left, top = letterbox(image, self.size)
        blob = cv2.dnn.blobFromImage(padded, 1 / 255, swapRB=True)
        rows = self._session.run(None, {self._input: blob})[0][0]

        rows = rows[rows[:, 4] >= confidence]
        classes = rows[:, 5].astype(np.int64)
        keep = self._wanted[classes]
        rows, classes = rows[keep], classes[keep]

        height, width = image.shape[:2]
        boxes = (rows[:, :4] - (left, top, left, top)) / scale
        boxes = boxes.clip(0, (width, height, width, height))
        return boxes, rows[:, 4], classes

    def predict_closer(
        self, image: np.ndarray, confidence: float = 0.25, parts: int = CLOSER_PARTS
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Like `predict`, but also looks at enlarged tiles. Finds tiny objects, much slower."""
        height, width = image.shape[:2]
        side, corners = tile_corners(width, height, parts)
        results = [self.predict(image, confidence)]
        edge = side / 200
        for x, y in corners:
            tile = image[y : y + side, x : x + side]
            boxes, scores, classes = self.predict(tile, confidence)
            tile_h, tile_w = tile.shape[:2]
            # A box that touches an inner edge is cut in half. The next tile shows all of it.
            whole = (
                ((boxes[:, 0] > edge) | (x == 0))
                & ((boxes[:, 1] > edge) | (y == 0))
                & ((boxes[:, 2] < tile_w - edge) | (x + tile_w == width))
                & ((boxes[:, 3] < tile_h - edge) | (y + tile_h == height))
            )
            results.append((boxes[whole] + (x, y, x, y), scores[whole], classes[whole]))

        boxes, scores, classes = map(np.concatenate, zip(*results, strict=True))
        # The same object can be found in several tiles: keep its best box
        corner_size = np.concatenate([boxes[:, :2], boxes[:, 2:] - boxes[:, :2]], 1)
        keep = cv2.dnn.NMSBoxesBatched(
            corner_size.tolist(), scores.tolist(), classes.tolist(), confidence, 0.5
        )
        keep = np.asarray(keep, dtype=int).reshape(-1)
        return boxes[keep], scores[keep], classes[keep]
