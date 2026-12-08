from datetime import datetime, timedelta
from unittest.mock import AsyncMock

import pytest

from vision_service.contracts import VisionRule
from vision_service.recording.crossings import Crossing
from vision_service.recording.hikvision import HikvisionMedia, completed_recording_clips
from vision_service.recording.worker import Checkpoint, RecordingSource, RecordingWorker
from vision_service.settings import Settings
from vision_service.vision.backend import VisionBackend


START = datetime.fromisoformat("2026-12-01T19:00:00+08:00")


def recorded(start, end):
    return {"start": start.isoformat(), "end": end.isoformat()}


def test_crossing_the_hour_defers_the_entire_recording():
    boundary = START + timedelta(hours=1)
    start = boundary - timedelta(seconds=1)
    end = boundary + timedelta(seconds=70)
    records = [recorded(start, end)]

    assert list(completed_recording_clips(records, START, boundary, not_before=START)) == []
    assert list(completed_recording_clips(records, boundary, boundary + timedelta(hours=1), not_before=START)) == [(start, end)]


def test_long_recordings_keep_sdk_overlap_and_avoid_a_short_tail():
    end = START + timedelta(seconds=121)
    following_end = end + timedelta(seconds=30)
    records = [recorded(START, end), recorded(end, following_end)]

    clips = list(completed_recording_clips(records, START, following_end, not_before=START))

    assert clips == [
        (START, START + timedelta(seconds=117)),
        (START + timedelta(seconds=113), end),
        (end, following_end),
    ]


@pytest.mark.asyncio
async def test_midnight_batch_includes_recordings_indexed_the_previous_day(tmp_path, monkeypatch):
    media = HikvisionMedia("http://127.0.0.1:8080", "camera", tmp_path)
    midnight = START.replace(hour=0) + timedelta(days=1)
    start = midnight - timedelta(seconds=50)
    end = midnight + timedelta(minutes=1)
    command = AsyncMock(return_value={"recordings": [recorded(start, end)]})
    monkeypatch.setattr(media, "_command", command)

    clips = await media.list_completed_clips(midnight, midnight + timedelta(hours=1), not_before=START)

    assert [call.kwargs["date"] for call in command.await_args_list] == ["2026-12-01", "2026-12-02"]
    assert clips == [(start, end)]


@pytest.mark.asyncio
async def test_crossings_are_retried_and_a_visit_survives_restart(tmp_path):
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
    emit = AsyncMock(side_effect=[RuntimeError("no acknowledgement"), "accepted", "accepted"])
    source = RecordingSource(settings)
    worker = RecordingWorker(rule, source, VisionBackend(settings), emit)
    entry = Crossing(START, "enter_zone", b"evidence")
    checkpoint = Checkpoint(start_at=START, cursor=START)

    with pytest.raises(RuntimeError, match="no acknowledgement"):
        await worker._record_crossing(checkpoint, entry)
    assert checkpoint.last_crossing is None

    await worker._record_crossing(checkpoint, entry)
    assert emit.await_args_list[0].args[0].event_id == emit.await_args_list[1].args[0].event_id

    restarted = RecordingWorker(rule, source, VisionBackend(settings), emit)
    checkpoint = Checkpoint.read(restarted._path, START)
    await restarted._record_crossing(checkpoint, Crossing(START + timedelta(seconds=300), "exit_zone", b"evidence"))
    assert emit.await_count == 2
    await restarted._record_crossing(checkpoint, Crossing(START + timedelta(seconds=601), "exit_zone", b"evidence"))
    assert emit.await_count == 3


def test_snapshot_discards_hikvision_trailer(tmp_path):
    from vision_service.vision.minute_snapshots import save_snapshot

    jpeg = b"\xff\xd8payload\xff\xd9"
    target = tmp_path / "snapshot.jpg"
    save_snapshot(target, jpeg + b"\xff")
    assert target.read_bytes() == jpeg
    with pytest.raises(ValueError, match="incomplete"):
        save_snapshot(tmp_path / "missing.jpg", jpeg[:-2])
