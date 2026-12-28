"""Keeps the newest working model loaded and swaps it without stopping the service."""

import threading
from pathlib import Path

from app.core import constants
from app.core.exception import ModelNotReadyError
from app.core.logger import get_logger
from app.inference.predictor import Detector
from app.inference.registry import candidates
from app.monitoring.recorder import Recorder

logger = get_logger(__name__)


class ModelManager:
    def __init__(
        self,
        models_dir: Path = constants.MODELS_DIR,
        base_model: str = constants.BASE_MODEL,
        pinned: str | None = constants.MODEL_VERSION,
        refresh_seconds: float = constants.MODEL_REFRESH_SECONDS,
    ) -> None:
        self._models_dir = models_dir
        self._base_model = base_model
        self._pinned = pinned
        self._refresh_seconds = refresh_seconds
        self._path: Path | None = None
        self._loaded: tuple[Detector, Recorder | None] | None = None
        self._broken: set[Path] = set()
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None

    @property
    def loaded(self) -> tuple[Detector, Recorder | None]:
        """The model and its recorder, always as a matching pair."""
        if self._loaded is None:
            raise ModelNotReadyError("No model is available")
        return self._loaded

    @property
    def detector(self) -> Detector:
        return self.loaded[0]

    def refresh(self) -> None:
        """Load the best candidate. If it is broken, try the next one."""
        for path in candidates(self._models_dir, self._base_model, self._pinned):
            if path == self._path:
                return
            if path in self._broken:
                continue
            try:
                detector = Detector(path, constants.INFERENCE_THREADS)
            except Exception:
                logger.exception("Cannot load %s, trying the next model", path)
                self._broken.add(path)
                continue
            # Requests already running keep the old model until they finish
            self._loaded, self._path = (detector, self._recorder(path, detector)), path
            logger.info("Serving model %s", detector.version)
            return

    @staticmethod
    def _recorder(path: Path, detector: Detector) -> Recorder | None:
        try:
            return Recorder(path, detector.version)
        except Exception:  # predictions matter more than monitoring
            logger.exception("Cannot record predictions")
            return None

    def start(self) -> None:
        self.refresh()
        if self._loaded is None:
            logger.error("No model found in %s", self._models_dir)
        self._thread = threading.Thread(target=self._watch, name="model-refresh", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        if self._thread:
            self._thread.join()

    def _watch(self) -> None:
        while not self._stop.wait(self._refresh_seconds):
            try:
                self.refresh()
            except Exception:
                logger.exception("Model refresh failed")
