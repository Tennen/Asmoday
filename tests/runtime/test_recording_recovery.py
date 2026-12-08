from contextlib import asynccontextmanager
from datetime import datetime, timedelta
from pathlib import Path
from unittest.mock import AsyncMock

import pytest

from vision_service.contracts import VisionRule
from vision_service.recording import worker
from vision_service.recording.checkpoint import Checkpoint
from vision_service.recording.crossings import Crossing, RecordingDecodeError
from vision_service.recording.hikvision import MIN_EXPORT_DURATION, HikvisionMediaError
from vision_service.recording.program_stream import aligned_recording
from vision_service.settings import Settings
from vision_service.vision.backend import VisionBackend


START = datetime.fromisoformat("2026-12-02T07:00:00+08:00")
HOUR = START + timedelta(hours=1)


def test_hikvision_pack_alignment_preserves_header_and_original(tmp_path):
    vendor = b"IMKH" + bytes(36)
    fragment = b"fragment" + b"\x00\x00\x01\xba" + bytes(10)
    program_stream = b"\x00\x00\x01\xba\x44" + bytes(9) + b"video"
    original = tmp_path / "source.mp4"
    original.write_bytes(vendor + fragment + program_stream)

    with aligned_recording(original) as (path, repaired):
        assert repaired
        assert path.read_bytes() == vendor + program_stream
        assert original.read_bytes() == vendor + fragment + program_stream
    assert not path.exists()

    original.write_bytes(vendor + program_stream)
    with aligned_recording(original) as (path, repaired):
        assert path == original
        assert not repaired


class TestMedia:
    __test__ = False

    def __init__(self, clips):
        self.clips = clips
        self.read = []
        self.index_requests = 0

    async def list_completed_clips(self, after, through, *, not_before):
        self.index_requests += 1
        return self.clips

    @asynccontextmanager
    async def export(self, *, suffix, start, end):
        self.read.append((start, end))
        yield Path("test.mp4")


@pytest.fixture()
def job(tmp_path):
    settings = Settings(
        recording_rule_id="cat-toilet",
        recording_camera_device_id="camera",
        recording_spool_directory=tmp_path,
        recording_start_at=START,
        recording_state_directory=tmp_path,
        minute_snapshot_directory=tmp_path,
    )
    rule = VisionRule(
        id="cat-toilet", name="Cat toilet", camera={"device_id": "camera"},
        rtsp_source={"url": "rtsp://camera/stream"}, entity_selector={"value": "cat"},
        zone={"x": .1, "y": .1, "width": .4, "height": .4}, stay_threshold_seconds=5,
    )
    source = worker.RecordingSource(settings)
    source.media = TestMedia([
        (START + timedelta(minutes=n), START + timedelta(minutes=n, seconds=10))
        for n in (4, 8, 12)
    ])
    return worker.RecordingWorker(rule, source, VisionBackend(settings), AsyncMock()), source.media


@pytest.mark.asyncio
@pytest.mark.parametrize("empty_export", [False, True])
async def test_an_unreadable_clip_retries_three_times_then_later_clips_continue(job, monkeypatch, empty_export):
    task, media = job
    first, failing, last = media.clips
    export_clip = media.export

    @asynccontextmanager
    async def export(*, suffix, start, end):
        async with export_clip(suffix=suffix, start=start, end=end) as path:
            if empty_export and (start, end) == failing:
                raise HikvisionMediaError("hikvision_export_recording", 502, "Hikvision media export produced an empty file")
            yield path

    async def detect(path, start, end, *args):
        if (start, end) == failing:
            raise RecordingDecodeError("invalid stream")
        return 10, []

    monkeypatch.setattr(worker, "detect_crossings", detect)
    monkeypatch.setattr(media, "export", export)
    monkeypatch.setattr(worker, "CLIP_RETRY_DELAYS", (0, 0))
    checkpoint = Checkpoint.read(task._path, START)
    await task._process_window(checkpoint, HOUR)
    persisted = Checkpoint.read(task._path, START)

    assert media.read == [first, failing, failing, failing, last]
    assert persisted.cursor == HOUR
    assert persisted.window is None
    assert len(persisted.gaps) == 1
    assert (persisted.gaps[0].start, persisted.gaps[0].end) == failing


@pytest.mark.asyncio
async def test_short_hour_tail_uses_extra_decode_context_without_reporting_the_next_hour(job, monkeypatch):
    task, media = job
    start = HOUR - timedelta(seconds=1)
    padded_end = start + MIN_EXPORT_DURATION
    media.clips = [(start, HOUR)]

    async def detect(path, start, end, *args):
        assert end == padded_end
        return 16, [Crossing(HOUR, "enter_zone", b"evidence")]

    monkeypatch.setattr(worker, "detect_crossings", detect)
    await task._process_window(Checkpoint.read(task._path, START), HOUR)

    assert media.read == [(start, padded_end)]
    assert task._emit.await_count == 0
    persisted = Checkpoint.read(task._path, START)
    assert persisted.cursor == HOUR
    assert persisted.gaps == []


@pytest.mark.asyncio
async def test_deferred_recording_reports_crossings_before_the_batch_boundary(job, monkeypatch):
    task, media = job
    crossing_at = HOUR - timedelta(seconds=1)
    media.clips = [(HOUR - timedelta(seconds=15), HOUR + timedelta(seconds=30))]
    monkeypatch.setattr(worker, "detect_crossings", AsyncMock(return_value=(20, [
        Crossing(crossing_at, "enter_zone", b"evidence")
    ])))

    checkpoint = Checkpoint(start_at=START, cursor=HOUR)
    await task._process_window(checkpoint, HOUR + timedelta(hours=1))

    assert task._emit.await_args.args[0].observed_at == crossing_at


@pytest.mark.asyncio
async def test_recovery_resumes_the_pending_clip_without_repeating_the_prefix(job, monkeypatch):
    task, media = job
    first, problem, last = media.clips
    outage = True

    async def detect(path, start, end, *args):
        if (start, end) == problem and outage:
            raise worker.HikvisionMediaError("hikvision_export_recording", 502, "gateway unavailable")
        return 10, []

    monkeypatch.setattr(worker, "detect_crossings", detect)
    with pytest.raises(worker.HikvisionMediaError):
        await task._process_window(Checkpoint.read(task._path, START), HOUR)
    persisted = Checkpoint.read(task._path, START)
    assert persisted.cursor == START
    assert persisted.window.next_clip == 1

    outage = False
    await task._process_window(persisted, HOUR)
    assert media.index_requests == 1
    assert media.read == [first, problem, problem, last]
    assert Checkpoint.read(task._path, START).cursor == HOUR


def test_recording_spool_cleans_expired_exports_and_repair_files(tmp_path):
    import os
    import time

    from vision_service.recording.hikvision import HikvisionMedia

    media = HikvisionMedia("http://127.0.0.1:8080", "camera", tmp_path)
    now = time.time()
    expired = now - 3 * 3600
    old_recording = tmp_path / "ac3139b0-9dea-4ca1-9ae3-1e5e60d3796c.mp4"
    repair_copy = tmp_path / ".aligned-x0z_graf.mpg"
    old_job = tmp_path / ".export-12345"
    active_job = tmp_path / ".export-67890"
    unrelated = tmp_path / "manual-recording.mp4"
    for directory in (old_job, active_job):
        directory.mkdir()
        (directory / "recording.mp4").write_bytes(b"video")
    for video in (old_recording, repair_copy, unrelated):
        video.write_bytes(b"video")
    for path in (old_recording, repair_copy, old_job, unrelated):
        os.utime(path, (expired, expired))

    media.cleanup_stale_exports(now)

    assert set(tmp_path.iterdir()) == {active_job, unrelated}
