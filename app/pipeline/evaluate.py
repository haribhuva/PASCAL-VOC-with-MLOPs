"""Score a model exactly as the API runs it: same ONNX file, same code."""

import statistics
import time
from pathlib import Path

import numpy as np

from app.core.constants import MONITOR_CONFIDENCE
from app.inference.predictor import Detector, decode_image
from app.monitoring.drift import describe

IOU_LEVELS = np.linspace(0.5, 0.95, 10)


def box_iou(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """IoU of every box in `a` with every box in `b`."""
    top_left = np.maximum(a[:, None, :2], b[None, :, :2])
    bottom_right = np.minimum(a[:, None, 2:], b[None, :, 2:])
    overlap = (bottom_right - top_left).clip(0).prod(2)
    area_a, area_b = ((x[:, 2:] - x[:, :2]).prod(1) for x in (a, b))
    return overlap / (area_a[:, None] + area_b[None] - overlap + 1e-9)


def match(iou: np.ndarray) -> np.ndarray:
    """Mark which predictions are right at each IoU level.

    `iou` is (real boxes, predictions), already 0 where the classes differ. Each real box is
    used once and each prediction is used once, best overlap first.
    """
    correct = np.zeros((iou.shape[1], len(IOU_LEVELS)), dtype=bool)
    for level, threshold in enumerate(IOU_LEVELS):
        real, predicted = np.nonzero(iou >= threshold)
        order = iou[real, predicted].argsort()[::-1]
        pairs = np.stack([real, predicted], 1)[order]
        pairs = pairs[np.sort(np.unique(pairs[:, 1], return_index=True)[1])]
        pairs = pairs[np.sort(np.unique(pairs[:, 0], return_index=True)[1])]
        correct[pairs[:, 1], level] = True
    return correct


def read_labels(path: Path, width: int, height: int) -> tuple[np.ndarray, np.ndarray]:
    rows = np.array([line.split() for line in path.read_text().splitlines()], dtype=float)
    rows = rows.reshape(-1, 5)
    centre, half = rows[:, 1:3], rows[:, 3:5] / 2
    boxes = np.concatenate([centre - half, centre + half], 1) * (width, height, width, height)
    return rows[:, 0].astype(int), boxes


def evaluate(
    detector: Detector, data_dir: Path, split: str, names: list[str]
) -> tuple[dict, list[dict]]:
    """Return the scores, and a record of each prediction to compare live ones with."""
    from ultralytics.utils.metrics import ap_per_class

    # The base model has COCO class numbers, so translate through the names
    to_label = np.zeros(max(detector.names) + 1, dtype=int)
    for class_id, name in detector.names.items():
        to_label[class_id] = names.index(name)

    correct, scores, predicted, real, times = [], [], [], [], []
    records = []
    for path in sorted((data_dir / "images" / split).glob("*.jpg")):
        image = decode_image(path.read_bytes())
        start = time.perf_counter()
        boxes, confidence, classes = detector.predict(image, confidence=0.001)
        times.append((time.perf_counter() - start) * 1000)

        height, width = image.shape[:2]
        label_path = data_dir / "labels" / split / f"{path.stem}.txt"
        real_classes, real_boxes = read_labels(label_path, width, height)
        classes = to_label[classes]
        seen = confidence >= MONITOR_CONFIDENCE
        records.append(
            describe(image, confidence[seen].tolist(), [names[c] for c in classes[seen]])
        )
        iou = box_iou(real_boxes, boxes) * (real_classes[:, None] == classes[None])
        correct.append(match(iou))
        scores.append(confidence)
        predicted.append(classes)
        real.append(real_classes)

    result = ap_per_class(*map(np.concatenate, (correct, scores, predicted, real)))
    precision, recall, ap, class_ids = result[2], result[3], result[5], result[6]
    metrics = {
        "split": split,
        "images": len(times),
        "map50_95": round(float(ap.mean()), 4),
        "map50": round(float(ap[:, 0].mean()), 4),
        "precision": round(float(precision.mean()), 4),
        "recall": round(float(recall.mean()), 4),
        "latency_ms": round(statistics.median(times), 1),
        "ap_per_class": {
            names[int(c)]: round(float(a.mean()), 4) for c, a in zip(class_ids, ap, strict=True)
        },
    }
    return metrics, records
