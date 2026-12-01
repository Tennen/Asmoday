import asyncio
import logging
import os
from datetime import datetime
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import Any, Self
from urllib.parse import urlsplit

import numpy as np

from vision_service.settings import Settings
from vision_service.vision.zone import encode_frame

logger = logging.getLogger(__name__)


def stream_address(url: str) -> tuple[str | None, int, str, str]:
    parts = urlsplit(url)
    return parts.hostname, parts.port or 554, parts.path, parts.query


class MinuteSnapshotWriter:
    def __init__(self, directory: Path, jpeg_quality: int) -> None:
        self._directory = directory
        self._jpeg_quality = jpeg_quality
        self._slot: int | None = None
        self._pending: asyncio.Task[None] | None = None

    @classmethod
    def for_stream(cls, url: str, settings: Settings) -> Self | None:
        source = settings.minute_snapshot_source
        directory = settings.minute_snapshot_directory
        if source and directory and stream_address(url) == stream_address(source):
            return cls(directory, settings.jpeg_quality)
        return None

    def submit(self, frame: np.ndarray[Any, Any], observed_at: datetime) -> None:
        slot = int(observed_at.timestamp()) // 60
        if self._slot == slot or (self._pending is not None and not self._pending.done()):
            return
        self._slot = slot
        target = minute_snapshot_path(self._directory, observed_at)
        self._pending = asyncio.create_task(asyncio.to_thread(self._save, target, frame))

    async def finish(self) -> None:
        if self._pending is not None:
            await self._pending

    def _save(self, target: Path, frame: np.ndarray[Any, Any]) -> None:
        try:
            if not target.exists():
                jpeg = encode_frame(frame=frame, jpeg_quality=self._jpeg_quality)
                save_snapshot(target, jpeg)
        except Exception:
            logger.exception("failed to save minute snapshot path=%s", target)


def minute_snapshot_path(directory: Path, observed_at: datetime) -> Path:
    local_time = observed_at.astimezone()
    return directory / local_time.date().isoformat() / local_time.strftime("%H-%M%z.jpg")


def save_snapshot(target: Path, jpeg: bytes) -> None:
    end = jpeg.rfind(b"\xff\xd9")
    if not jpeg.startswith(b"\xff\xd8") or end < 2:
        raise ValueError("invalid or incomplete JPEG snapshot")
    # Some cameras append a vendor byte after the JPEG end marker.
    jpeg = jpeg[:end + 2]
    target.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=target.parent, prefix=".snapshot-") as pending:
        pending.write(jpeg)
        pending.flush()
        try:
            os.link(pending.name, target)
        except FileExistsError:
            pass
