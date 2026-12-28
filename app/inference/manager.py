"""Keeps the newest working model loaded and swaps it without stopping the service."""

import threading
from pathlib import Path

from app.core import constants
from app.core.exception import ModelNotReadyError, UnknownModelError
from app.core.logger import get_logger
from app.inference.predictor import Detector
from app.inference.registry import base_models, candidates, read_metadata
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
        self._others: dict[str, Detector] = {}
        self._others_lock = threading.Lock()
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

    def get(self, version: str | None) -> tuple[Detector, Recorder | None]:
        """The current model, or another one to compare it with. Only the current one records."""
        current = self.loaded
        if version is None or version == current[0].version:
            return current
        with self._others_lock:  # load each one once, and only when somebody asks for it
            if version not in self._others:
                for path in base_models(self._models_dir):
                    if read_metadata(path)["version"] == version:
                        self._others[version] = Detector(path, constants.INFERENCE_THREADS)
                        break
                else:
                    raise UnknownModelError(f"There is no model called {version}")
            return self._others[version], None

    def scores(self) -> list[dict]:
        """Every model that `get` accepts, current one first, with its scores on the val photos."""
        current = self.loaded[0].version
        paths = dict.fromkeys([self._path, *base_models(self._models_dir)])
        found = [read_metadata(path) for path in paths]
        return [
            {
                "version": metadata["version"],
                "current": metadata["version"] == current,
                "metrics": metadata.get("metrics"),
            }
            for metadata in found
        ]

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
