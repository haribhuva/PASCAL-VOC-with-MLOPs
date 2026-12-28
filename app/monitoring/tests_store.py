"""Keep every tested photo together with its result.

<folder>/<time>-<id>/photo.jpg      the uploaded file, unchanged
<folder>/<time>-<id>/result.json    settings and everything the model found
"""

import json
import secrets
from datetime import UTC, datetime
from pathlib import Path

from app.core import constants
from app.core.logger import get_logger

logger = get_logger(__name__)


def _extension(data: bytes) -> str:
    # From the content, because a file name sent by a caller can't be trusted
    if data.startswith(b"\x89PNG"):
        return "png"
    if data[:4] == b"RIFF" and data[8:12] == b"WEBP":
        return "webp"
    return "jpg" if data.startswith(b"\xff\xd8") else "bin"


def save_test(data: bytes, result: dict, folder: Path = constants.TESTS_DIR) -> None:
    now = datetime.now(UTC)
    name = f"{now:%Y%m%dT%H%M%S}-{secrets.token_hex(3)}"
    try:
        staging = folder / f".{name}"
        staging.mkdir(parents=True)
        (staging / f"photo.{_extension(data)}").write_bytes(data)
        result = {"time": now.isoformat(timespec="seconds"), **result}
        (staging / "result.json").write_text(json.dumps(result, indent=2) + "\n")
        staging.rename(folder / name)  # appears only when complete
    except OSError:  # e.g. disk full: the caller already has the answer
        logger.exception("Cannot save this test")
