from datetime import datetime, timedelta
from unittest.mock import AsyncMock

import pytest

from vision_service.contracts import VisionRule
from vision_service.recording.crossings import Crossing
from vision_service.recording.hikvision import clip_ranges
from vision_service.recording.worker import Checkpoint, RecordingSource, RecordingWorker
from vision_service.settings import Settings
from vision_service.vision.backend import VisionBackend


START = datetime.fromisoformat("2026-12-01T19:00:00+08:00")


def test_clip_ranges_keep_a_boundary_overlap_and_skip_camera_gaps():
    def record(left, right):
        return {
            "start": (START + timedelta(seconds=left)).isoformat(),
            "end": (START + timedelta(seconds=right)).isoformat(),
        }

    result = clip_ranges(
        [record(-10, 65), record(45, 165), record(540, 545)],
        START,
        START + timedelta(seconds=600),
    )
    assert [
        ((left - START).total_seconds(), (right - START).total_seconds())
        for left, right in result
    ] == [(0, 120), (116, 165), (540, 545)]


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
