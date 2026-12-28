"""Log every prediction and check each full window of them for drift.

<folder>/predictions/<model version>.jsonl      one line per prediction
<folder>/drift/<model version>-00001.json       one report per window
"""

import json
import threading
from datetime import UTC, datetime
from pathlib import Path

from app.core import constants
from app.core.logger import get_logger
from app.inference.registry import read_reference
from app.monitoring.drift import compare

logger = get_logger(__name__)


def _now() -> str:
    return datetime.now(UTC).isoformat(timespec="milliseconds")


class Recorder:
    """One per loaded model."""

    def __init__(
        self,
        model_path: Path,
        version: str,
        folder: Path = constants.MONITORING_DIR,
        window: int = constants.DRIFT_WINDOW,
        limit: float = constants.DRIFT_LIMIT,
    ) -> None:
        self._version, self._window, self._limit = version, window, limit
        self._reference = read_reference(model_path)
        self._log = folder / "predictions" / f"{version}.jsonl"
        self._reports = folder / "drift"
        self._lock = threading.Lock()
        self._log.parent.mkdir(parents=True, exist_ok=True)
        self._reports.mkdir(parents=True, exist_ok=True)
        # Continue where the last run stopped, so a restart loses nothing
        lines = self._log.read_text().splitlines() if self._log.is_file() else []
        self._windows, remaining = divmod(len(lines), window)
        self._recent = [json.loads(line) for line in lines[len(lines) - remaining :]]
        last = self._reports / f"{version}-{self._windows:05}.json"
        self._latest = json.loads(last.read_text()) if last.is_file() else None

    def add(self, record: dict) -> None:
        with self._lock:
            # Reopened every time, so the file can be moved or deleted while we run
            with self._log.open("a") as file:
                file.write(json.dumps({"time": _now(), **record}) + "\n")
            self._recent.append(record)
            if len(self._recent) >= self._window:
                recent, self._recent = self._recent, []
                self._windows += 1
                self._check(recent)

    def _check(self, recent: list[dict]) -> None:
        if not self._reference:
            return
        scores = compare(self._reference, recent)
        drifted = [name for name, value in scores.items() if value > self._limit]
        self._latest = {
            "version": self._version,
            "window": self._windows,
            "time": _now(),
            "predictions": len(recent),
            "drifted": drifted,
            "psi": scores,
        }
        path = self._reports / f"{self._version}-{self._windows:05}.json"
        path.write_text(json.dumps(self._latest, indent=2) + "\n")
        if drifted:
            logger.warning("Drift in %s: %s", ", ".join(drifted), scores)

    def status(self) -> dict:
        return {
            "model_version": self._version,
            "can_check": bool(self._reference),
            "waiting": len(self._recent),
            "window": self._window,
            "latest": self._latest,
        }
