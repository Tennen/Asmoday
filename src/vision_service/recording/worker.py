import asyncio
import json
import logging
from dataclasses import dataclass
from datetime import datetime, timedelta
from pathlib import Path
from tempfile import NamedTemporaryFile
from uuid import NAMESPACE_URL, uuid5

import httpx

from vision_service.contracts import VisionRule
from vision_service.recording.crossings import Crossing, detect_crossings
from vision_service.recording.hikvision import CLIP_OVERLAP, MEDIA_NAME, HikvisionMedia
from vision_service.runtime.events import EventEvidence, RuleEvent
from vision_service.settings import Settings
from vision_service.vision.backend import VisionBackend
from vision_service.vision.minute_snapshots import minute_snapshot_path, save_snapshot
from vision_service.vision.pipeline import EmitRuleEvent, WorkerSnapshot, WorkerState

logger = logging.getLogger(__name__)
HOUR = timedelta(hours=1)
VISIT_GAP = timedelta(minutes=5)
RETRY_SECONDS = 30


@dataclass(slots=True)
class Checkpoint:
    cursor: datetime
    last_crossing: datetime | None = None

    @classmethod
    def read(cls, path: Path, start_at: datetime) -> "Checkpoint":
        if not path.exists():
            return cls(start_at)
        data = json.loads(path.read_text())
        if data["start_at"] != start_at.isoformat():
            raise RuntimeError("recording start time differs from the saved checkpoint")
        return cls(
            datetime.fromisoformat(data["cursor"]),
            datetime.fromisoformat(data["last_crossing"]) if data["last_crossing"] else None,
        )

    def save(self, path: Path, start_at: datetime) -> None:
        path.parent.mkdir(parents=True, mode=0o700, exist_ok=True)
        data = {
            "start_at": start_at.isoformat(),
            "cursor": self.cursor.isoformat(),
            "last_crossing": self.last_crossing.isoformat() if self.last_crossing else None,
        }
        temp_path: Path | None = None
        try:
            with NamedTemporaryFile(mode="w", dir=path.parent, prefix=".checkpoint-", delete=False) as temp:
                temp_path = Path(temp.name)
                json.dump(data, temp)
            temp_path.replace(path)
        finally:
            if temp_path is not None:
                temp_path.unlink(missing_ok=True)


class RecordingSource:
    def __init__(self, settings: Settings) -> None:
        spool = settings.recording_spool_directory
        start_at = settings.recording_start_at
        device_id = settings.recording_camera_device_id
        directory = settings.minute_snapshot_directory
        if spool is None or start_at is None or start_at.utcoffset() is None or not device_id or directory is None:
            raise ValueError("recording mode requires camera ID, spool, start time with offset and snapshot directory")
        self.media = HikvisionMedia(settings.recording_gateway_url, device_id, spool)
        self.settings = settings
        self.start_at = start_at
        self.spool = spool
        self.snapshot_directory = directory
        self.snapshot_error: str | None = None
        self.last_snapshot_at: datetime | None = None
        self._snapshot_task: asyncio.Task[None] | None = None

    def matches(self, rule: VisionRule) -> bool:
        return (
            rule.id == self.settings.recording_rule_id
            and rule.camera.device_id == self.settings.recording_camera_device_id
        )

    def status(self, processed_until: datetime | None) -> dict:
        return {
            "rule_id": self.settings.recording_rule_id,
            "last_snapshot_at": self.last_snapshot_at,
            "snapshot_error": self.snapshot_error,
            "processed_until": processed_until,
        }

    def start(self) -> None:
        if self._snapshot_task is None:
            self._snapshot_task = asyncio.create_task(self._capture_minutes())

    async def stop(self) -> None:
        if self._snapshot_task is not None:
            self._snapshot_task.cancel()
            await asyncio.gather(self._snapshot_task, return_exceptions=True)
            self._snapshot_task = None

    async def _capture_minutes(self) -> None:
        cleaned_hour = None
        while True:
            now = datetime.now().astimezone()
            stamp = now.timestamp()
            if cleaned_hour != int(stamp // 3600):
                cleaned_hour = int(stamp // 3600)
                try:
                    await asyncio.to_thread(self._cleanup_spool, stamp)
                except OSError:
                    logger.exception("could not clean expired Hikvision media exports")

            target = minute_snapshot_path(self.snapshot_directory, now)
            try:
                if not target.exists():
                    async with self.media.export(suffix=".jpg") as image:
                        await asyncio.to_thread(save_snapshot, target, image.read_bytes())
                    logger.info("saved Hikvision SDK snapshot minute=%s", now.replace(second=0, microsecond=0).isoformat())
                self.last_snapshot_at = now
                self.snapshot_error = None
            except (OSError, RuntimeError, ValueError, KeyError, httpx.HTTPError) as exc:
                self.snapshot_error = str(exc)
                logger.warning("Hikvision SDK minute snapshot failed: %s", exc)
                await asyncio.sleep(10)
                continue
            await asyncio.sleep(max(0, 60 - datetime.now().timestamp() % 60))

    def _cleanup_spool(self, now: float) -> None:
        for path in self.spool.glob("*"):
            if MEDIA_NAME.fullmatch(path.name) and path.lstat().st_mtime < now - 7200:
                path.unlink(missing_ok=True)


class RecordingWorker:
    def __init__(self, rule: VisionRule, source: RecordingSource, backend: VisionBackend, emit: EmitRuleEvent) -> None:
        self._rule = rule
        self._source = source
        self._backend = backend
        self._emit = emit
        key = uuid5(NAMESPACE_URL, f"{rule.camera.device_id}/{rule.id}")
        self._path = source.settings.recording_state_directory / f"{key}.json"
        self._task: asyncio.Task[None] | None = None
        self._last_error: str | None = None
        self._state: WorkerState = "starting"
        self._last_frame_at: datetime | None = None
        self.processed_until: datetime | None = None
        self._emitted = 0

    @property
    def rule_id(self) -> str:
        return self._rule.id

    def matches(self, rule: VisionRule) -> bool:
        return self._rule == rule

    def snapshot(self) -> WorkerSnapshot:
        return WorkerSnapshot(
            rule_id=self._rule.id,
            camera_device_id=self._rule.camera.device_id,
            state=self._state,
            active=self._task is not None,
            last_frame_at=self._last_frame_at,
            last_error=self._last_error,
            emitted_threshold_events=self._emitted,
        )

    async def start(self) -> None:
        if self._task is None:
            self._task = asyncio.create_task(self._run())

    async def stop(self) -> None:
        if self._task is not None:
            self._task.cancel()
            await asyncio.gather(self._task, return_exceptions=True)
            self._task = None
        self._state = "stopped"

    async def _run(self) -> None:
        while True:
            try:
                checkpoint = Checkpoint.read(self._path, self._source.start_at)
                self.processed_until = checkpoint.cursor
                self._last_error = None
                self._state = "running"
                now = datetime.now().astimezone()
                hour = now.replace(minute=0, second=0, microsecond=0)
                matured_end = hour - HOUR
                while checkpoint.cursor < matured_end:
                    cursor = checkpoint.cursor.astimezone()
                    end = cursor.replace(minute=0, second=0, microsecond=0) + HOUR
                    await self._process_window(checkpoint, min(end, matured_end))
                await asyncio.sleep(max(1, (hour + HOUR).timestamp() - datetime.now().timestamp()))
            except Exception as exc:
                self._last_error = str(exc)
                self._state = "degraded"
                logger.exception("Hikvision recording analysis failed rule_id=%s; will retry", self.rule_id)
                await asyncio.sleep(RETRY_SECONDS)

    async def _process_window(self, checkpoint: Checkpoint, end: datetime) -> None:
        start = checkpoint.cursor
        scan_start = max(self._source.start_at, start - CLIP_OVERLAP)
        clips = await self._source.media.list_clips(scan_start.astimezone(), end.astimezone())
        frames = 0
        previous_events = self._emitted
        for clip_start, clip_end in clips:
            async with self._source.media.export(suffix=".mp4", start=clip_start, end=clip_end) as clip:
                count, events = await detect_crossings(
                    clip, clip_start, clip_end, self._rule, self._source.settings, self._backend
                )
            frames += count
            self._last_frame_at = clip_end
            for crossing in events:
                if crossing.observed_at >= start:
                    await self._record_crossing(checkpoint, crossing)
        checkpoint.cursor = end
        checkpoint.save(self._path, self._source.start_at)
        self.processed_until = end
        logger.info(
            "processed Hikvision recording window rule_id=%s start=%s end=%s clips=%d samples=%d visits=%d",
            self.rule_id, start.isoformat(), end.isoformat(), len(clips), frames, self._emitted - previous_events,
        )

    async def _record_crossing(self, checkpoint: Checkpoint, crossing: Crossing) -> None:
        at = crossing.observed_at
        last = checkpoint.last_crossing
        if last is not None and at <= last:
            return
        if last is None or at - last > VISIT_GAP:
            key = uuid5(NAMESPACE_URL, f"{self._rule.camera.device_id}/{self.rule_id}/{at.timestamp():.3f}")
            await self._emit(RuleEvent(
                rule_id=self.rule_id,
                camera_device_id=self._rule.camera.device_id,
                status="threshold_met",
                observed_at=at,
                dwell_seconds=0,
                entity_value=self._rule.entity_selector.value,
                event_id=f"{self._source.settings.event_id_prefix}-{key}",
                metadata={"source": "hikvision_recording", "direction": crossing.direction},
                evidence=(EventEvidence(phase="middle", captured_at=at, image_bytes=crossing.evidence),),
            ))
            self._emitted += 1
        checkpoint.last_crossing = at
        checkpoint.save(self._path, self._source.start_at)
