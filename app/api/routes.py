import threading
import time
from typing import Annotated

from fastapi import APIRouter, File, HTTPException, Query, Request, UploadFile

from app.core.constants import (
    DEFAULT_CONFIDENCE,
    INFERENCE_CONCURRENCY,
    MAX_UPLOAD_BYTES,
    MONITOR_CONFIDENCE,
    QUEUE_TIMEOUT_SECONDS,
)
from app.core.exception import ServiceBusyError
from app.core.logger import get_logger
from app.entity.schemas import Detection, HealthResponse, PredictResponse
from app.inference.predictor import decode_image
from app.monitoring.drift import describe

logger = get_logger(__name__)
router = APIRouter()

# More predictions at once than the CPU can handle would only make all of them slower
_slots = threading.BoundedSemaphore(INFERENCE_CONCURRENCY)


@router.get("/health")
def health(request: Request) -> HealthResponse:
    return HealthResponse(status="ok", model_version=request.app.state.models.detector.version)


@router.get("/drift")
def drift(request: Request) -> dict:
    """The last drift report, and how many predictions wait for the next one."""
    recorder = request.app.state.models.loaded[1]
    if recorder is None:
        raise HTTPException(503, "Predictions are not being recorded")
    return recorder.status()


# A plain `def`: FastAPI runs it in a worker thread, so the server stays responsive
@router.post("/predict")
def predict(
    request: Request,
    file: Annotated[UploadFile, File()],
    confidence: Annotated[float, Query(ge=0.01, le=1)] = DEFAULT_CONFIDENCE,
) -> PredictResponse:
    if (file.size or 0) > MAX_UPLOAD_BYTES:
        raise HTTPException(413, f"File is larger than {MAX_UPLOAD_BYTES // 1024**2} MB")
    image = decode_image(file.file.read())
    detector, recorder = request.app.state.models.loaded

    if not _slots.acquire(timeout=QUEUE_TIMEOUT_SECONDS):
        raise ServiceBusyError("Too many requests, try again shortly")
    try:
        start = time.perf_counter()
        boxes, scores, classes = detector.predict(image, min(confidence, MONITOR_CONFIDENCE))
        elapsed = (time.perf_counter() - start) * 1000
    finally:
        _slots.release()

    found = [
        (detector.names[c], s, b)
        for b, s, c in zip(boxes.tolist(), scores.tolist(), classes.tolist(), strict=True)
    ]
    if recorder:
        try:
            seen = [(name, s) for name, s, _ in found if s >= MONITOR_CONFIDENCE]
            record = describe(image, [s for _, s in seen], [name for name, _ in seen])
            recorder.add({**record, "inference_ms": round(elapsed, 1)})
        except Exception:  # e.g. disk full: the caller must still get an answer
            logger.exception("Cannot record this prediction")

    height, width = image.shape[:2]
    return PredictResponse(
        model_version=detector.version,
        width=width,
        height=height,
        inference_ms=round(elapsed, 1),
        detections=[
            Detection(name=name, confidence=round(s, 4), box=[round(v, 1) for v in box])
            for name, s, box in found
            if s >= confidence
        ],
    )
