import asyncio
import logging
from datetime import datetime, timedelta
from pathlib import Path
from uuid import NAMESPACE_URL, uuid5

import httpx

from vision_service.contracts import VisionRule
from vision_service.recording.checkpoint import Checkpoint, Clip, RecordingGap, RecordingWindow
from vision_service.recording.crossings import Crossing, RecordingDecodeError, detect_crossings
from vision_service.recording.hikvision import (
    CLIP_OVERLAP,
    MIN_EXPORT_DURATION,
    HikvisionMedia,
    HikvisionMediaError,
)
from vision_service.runtime.events import EventEvidence, RuleEvent
from vision_service.settings import Settings
from vision_service.vision.backend import VisionBackend
from vision_service.vision.minute_snapshots import minute_snapshot_path, save_snapshot
from vision_service.vision.pipeline import EmitRuleEvent, WorkerSnapshot, WorkerState

logger = logging.getLogger(__name__)
HOUR = timedelta(hours=1)
VISIT_GAP = timedelta(minutes=5)
CLIP_RETRY_DELAYS = (5, 15)
SERVICE_RETRY_DELAYS = (30, 120, 300)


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
        self.snapshot_directory = directory
        self.snapshot_error: str | None = None
        self.last_snapshot_at: datetime | None = None
        self._snapshot_task: asyncio.Task[None] | None = None

    def matches(self, rule: VisionRule) -> bool:
        return (
            rule.id == self.settings.recording_rule_id
            and rule.camera.device_id == self.settings.recording_camera_device_id
        )

    def status(self, worker: "RecordingWorker | None") -> dict:
        return {
            "rule_id": self.settings.recording_rule_id,
            "last_snapshot_at": self.last_snapshot_at,
            "snapshot_error": self.snapshot_error,
            "paused": self.settings.recording_paused,
            **(worker.progress() if worker is not None else {}),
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
                    await asyncio.to_thread(self.media.cleanup_stale_exports, stamp)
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
        self._gaps: list[RecordingGap] = []

    @property
    def rule_id(self) -> str:
        return self._rule.id

    def matches(self, rule: VisionRule) -> bool:
        return self._rule == rule

    def snapshot(self) -> WorkerSnapshot:
        return WorkerSnapshot(
            rule_id=self._rule.id,
            camera_device_id=self._rule.camera.device_id,
            state="degraded" if self._task is not None and self._gaps else self._state,
            active=self._task is not None,
            last_frame_at=self._last_frame_at,
            last_error=self._last_error or (
                f"{len(self._gaps)} recording segment(s) remain unreadable" if self._gaps else None
            ),
            emitted_threshold_events=self._emitted,
        )

    def progress(self) -> dict:
        return {
            "processed_until": self.processed_until,
            "last_completed_clip_end": self._last_frame_at,
            "gap_count": len(self._gaps),
            "recent_gaps": [gap.model_dump(mode="json") for gap in self._gaps[-5:]],
        }

    async def start(self) -> None:
        if self._source.settings.recording_paused:
            checkpoint = Checkpoint.read(self._path, self._source.start_at)
            self.processed_until = checkpoint.cursor
            self._gaps = checkpoint.gaps
            self._state = "stopped"
            return
        if self._task is None:
            self._task = asyncio.create_task(self._run())

    async def stop(self) -> None:
        if self._task is not None:
            self._task.cancel()
            await asyncio.gather(self._task, return_exceptions=True)
            self._task = None
        self._state = "stopped"

    async def _run(self) -> None:
        consecutive_errors = 0
        while True:
            try:
                checkpoint = Checkpoint.read(self._path, self._source.start_at)
                self.processed_until = checkpoint.cursor
                self._gaps = checkpoint.gaps
                now = datetime.now().astimezone()
                hour = now.replace(minute=0, second=0, microsecond=0)
                matured_end = hour - HOUR
                while checkpoint.cursor < matured_end:
                    cursor = checkpoint.cursor.astimezone()
                    end = cursor.replace(minute=0, second=0, microsecond=0) + HOUR
                    await self._process_window(checkpoint, min(end, matured_end))
                    consecutive_errors = 0
                self._last_error = None
                self._state = "running"
                await asyncio.sleep(max(1, (hour + HOUR).timestamp() - datetime.now().timestamp()))
            except Exception as exc:
                delay = SERVICE_RETRY_DELAYS[min(consecutive_errors, len(SERVICE_RETRY_DELAYS) - 1)]
                consecutive_errors += 1
                self._last_error = str(exc)
                self._state = "degraded"
                logger.exception(
                    "Hikvision recording worker paused rule_id=%s retry_in=%ss",
                    self.rule_id, delay,
                )
                await asyncio.sleep(delay)

    async def _process_window(self, checkpoint: Checkpoint, end: datetime) -> None:
        start = checkpoint.cursor
        window = checkpoint.window
        if window is None:
            scan_start = max(self._source.start_at, start - CLIP_OVERLAP)
            clips = await self._source.media.list_clips(scan_start.astimezone(), end.astimezone())
            window = RecordingWindow(end=end, clips=clips)
            checkpoint.window = window
            checkpoint.save(self._path)

        frames = 0
        previous_events = self._emitted
        initial_clip = window.next_clip
        while window.next_clip < len(window.clips):
            clip = window.clips[window.next_clip]
            result = await self._read_clip(checkpoint, window, clip)
            if result is not None:
                count, events = result
                for crossing in sorted(events, key=lambda item: item.observed_at):
                    if start <= crossing.observed_at < clip[1]:
                        await self._record_crossing(checkpoint, crossing)
                frames += count
                self._last_frame_at = clip[1]
            window.next_clip += 1
            window.media_attempts = 0
            checkpoint.save(self._path)
            self._last_error = None
            self._state = "running"

        checkpoint.cursor = window.end
        checkpoint.window = None
        checkpoint.save(self._path)
        self.processed_until = checkpoint.cursor
        logger.info(
            "processed Hikvision recording window rule_id=%s start=%s end=%s clips=%d samples=%d visits=%d gaps_total=%d",
            self.rule_id, start.isoformat(), window.end.isoformat(), len(window.clips) - initial_clip,
            frames, self._emitted - previous_events, len(checkpoint.gaps),
        )

    async def _read_clip(
        self, checkpoint: Checkpoint, window: RecordingWindow, clip: Clip
    ) -> tuple[int, list[Crossing]] | None:
        start, end = clip
        export_end = max(end, start + MIN_EXPORT_DURATION)
        if export_end > end:
            # Hour boundaries can leave a tail too short for the SDK to export.
            # Wait for the additional decode context to reach the same delay.
            ready_at = export_end + HOUR
            delay = (ready_at - datetime.now(tz=ready_at.tzinfo)).total_seconds()
            if delay > 0:
                await asyncio.sleep(delay)
        while True:
            try:
                async with self._source.media.export(suffix=".mp4", start=start, end=export_end) as path:
                    return await detect_crossings(
                        path, start, export_end, self._rule, self._source.settings, self._backend
                    )
            except (RecordingDecodeError, HikvisionMediaError) as exc:
                if isinstance(exc, HikvisionMediaError) and not exc.clip_failure:
                    raise
                attempt = window.media_attempts + 1
                self._last_error = str(exc)
                self._state = "degraded"
                if attempt > len(CLIP_RETRY_DELAYS):
                    if isinstance(exc, HikvisionMediaError) and not exc.empty_export:
                        # A vendor download error alone cannot distinguish a bad
                        # clip from an unreachable camera.
                        async with self._source.media.export(suffix=".jpg"):
                            pass
                    checkpoint.gaps.append(RecordingGap(start=start, end=end, error=str(exc)))
                    logger.error(
                        "Hikvision recording gap rule_id=%s start=%s end=%s attempts=%d error=%s",
                        self.rule_id, start.isoformat(), end.isoformat(), attempt, exc,
                    )
                    return None
                window.media_attempts = attempt
                checkpoint.save(self._path)
                delay = CLIP_RETRY_DELAYS[attempt - 1]
                logger.warning(
                    "Hikvision clip retry rule_id=%s start=%s end=%s attempt=%d retry_in=%ss error=%s",
                    self.rule_id, start.isoformat(), end.isoformat(), attempt, delay, exc,
                )
                await asyncio.sleep(delay)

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
        checkpoint.save(self._path)
