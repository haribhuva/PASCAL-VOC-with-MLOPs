from pydantic import BaseModel


class Detection(BaseModel):
    name: str
    confidence: float
    box: tuple[float, float, float, float]  # x1, y1, x2, y2 in pixels of the uploaded photo


class PredictResponse(BaseModel):
    model_version: str
    width: int
    height: int
    inference_ms: float
    detections: list[Detection]


class HealthResponse(BaseModel):
    status: str
    model_version: str
