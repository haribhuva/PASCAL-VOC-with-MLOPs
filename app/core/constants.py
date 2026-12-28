"""Paths and serving settings. Every setting can be changed with an environment variable."""

import os
from pathlib import Path

MODELS_DIR = Path(os.getenv("MODELS_DIR", "models"))
BASE_MODEL = os.getenv("BASE_MODEL", "yolo26n")  # served until a trained model exists
MODEL_VERSION = os.getenv("MODEL_VERSION") or None  # pin one version, e.g. to roll back
MODEL_REFRESH_SECONDS = float(os.getenv("MODEL_REFRESH_SECONDS", "30"))

# Two predictions at a time, sharing the CPU cores, gave the most photos per second in load tests
INFERENCE_CONCURRENCY = int(os.getenv("INFERENCE_CONCURRENCY", "2"))
INFERENCE_THREADS = int(
    os.getenv("INFERENCE_THREADS") or max(1, (os.cpu_count() or 1) // INFERENCE_CONCURRENCY)
)
QUEUE_TIMEOUT_SECONDS = float(os.getenv("QUEUE_TIMEOUT_SECONDS", "5"))

MONITORING_DIR = Path(os.getenv("MONITORING_DIR", "monitoring/live"))
TESTS_DIR = Path(os.getenv("TESTS_DIR", "monitoring/tests"))
SAVE_TESTS = os.getenv("SAVE_TESTS", "true").lower() == "true"
DRIFT_WINDOW = int(os.getenv("DRIFT_WINDOW", "200"))  # predictions per drift check
DRIFT_LIMIT = float(os.getenv("DRIFT_LIMIT", "0.25"))  # PSI above this counts as drift
MONITOR_CONFIDENCE = 0.25  # fixed, so logs stay comparable whatever the caller asks for

DEFAULT_CONFIDENCE = float(os.getenv("DEFAULT_CONFIDENCE", "0.25"))
MAX_UPLOAD_BYTES = int(os.getenv("MAX_UPLOAD_MB", "10")) * 1024 * 1024
MAX_IMAGE_PIXELS = 50_000_000
