from dataclasses import dataclass
from datetime import datetime, timedelta
from pathlib import Path

import cv2
import supervision as sv

from vision_service.contracts import VisionRule
from vision_service.recording.program_stream import aligned_recording
from vision_service.settings import Settings
from vision_service.vision.backend import VisionBackend
from vision_service.vision.zone import encode_annotated_frame, select_target_detections

SAMPLES_PER_SECOND = 2
TRACK_GAP_SECONDS = 2.5
ZONE_MARGIN = 0.008


@dataclass(frozen=True, slots=True)
class Crossing:
    observed_at: datetime
    direction: str
    evidence: bytes


@dataclass(slots=True)
class TrackSide:
    last_seen: float
    candidate: str | None = None
    candidate_at: float = 0
    confirmed: str | None = None
    confirmed_at: float = 0

    def observe(self, side: str, at: float) -> bool:
        if at - self.last_seen > TRACK_GAP_SECONDS:
            self.candidate = self.confirmed = None
        self.last_seen = at
        if side != self.candidate:
            self.candidate, self.candidate_at = side, at
            return False
        crossed = (
            self.confirmed is not None
            and self.confirmed != side
            and at - self.confirmed_at <= TRACK_GAP_SECONDS
        )
        self.confirmed, self.confirmed_at = side, at
        return crossed


class RecordingDecodeError(RuntimeError):
    pass


class SampledVideo:
    def __init__(self, path: Path, *, preserve_initial_pts: bool) -> None:
        self.capture = cv2.VideoCapture(str(path), cv2.CAP_FFMPEG)
        self.first_pts: float | None = 0.0 if preserve_initial_pts else None
        self.slot = -1

    def read(self):
        while self.capture.grab():
            pts = self.capture.get(cv2.CAP_PROP_POS_MSEC) / 1000
            if self.first_pts is None:
                self.first_pts = pts
            seconds = max(0, pts - self.first_pts)
            slot = int(seconds * SAMPLES_PER_SECOND + 1e-6)
            if slot > self.slot:
                success, frame = self.capture.retrieve()
                if not success:
                    raise RecordingDecodeError("could not decode Hikvision video frame")
                self.slot = slot
                return seconds, frame
        return None


async def detect_crossings(
    path: Path,
    start: datetime,
    end: datetime,
    rule: VisionRule,
    settings: Settings,
    backend: VisionBackend,
) -> tuple[int, list[Crossing]]:
    with aligned_recording(path) as (stream, repaired):
        return await _detect_crossings(stream, start, end, rule, settings, backend, repaired)


async def _detect_crossings(
    path: Path,
    start: datetime,
    end: datetime,
    rule: VisionRule,
    settings: Settings,
    backend: VisionBackend,
    repaired: bool,
) -> tuple[int, list[Crossing]]:
    video = SampledVideo(path, preserve_initial_pts=repaired)
    tracker = sv.ByteTrack()
    tracks: dict[int, TrackSide] = {}
    crossings: list[Crossing] = []
    samples = 0
    zone = rule.zone
    right, bottom = zone.x + zone.width, zone.y + zone.height
    try:
        if not video.capture.isOpened():
            raise RecordingDecodeError("could not open exported Hikvision recording")
        while sample := video.read():
            seconds, frame = sample
            observed_at = start + timedelta(seconds=seconds)
            if observed_at >= end:
                break
            samples += 1
            height, width = frame.shape[:2]
            batch = await backend.detect(frame)
            cats, mask = select_target_detections(batch=batch, entity_value=rule.entity_selector.value)
            detections = tracker.update_with_detections(cats)
            if detections.tracker_id is None:
                continue
            for track_id, box in zip(detections.tracker_id, detections.xyxy, strict=True):
                x, y = (box[0] + box[2]) / (2 * width), (box[1] + box[3]) / (2 * height)
                if zone.x + ZONE_MARGIN <= x <= right - ZONE_MARGIN and zone.y + ZONE_MARGIN <= y <= bottom - ZONE_MARGIN:
                    side = "inside"
                elif x < zone.x - ZONE_MARGIN or x > right + ZONE_MARGIN or y < zone.y - ZONE_MARGIN or y > bottom + ZONE_MARGIN:
                    side = "outside"
                else:
                    continue
                track = tracks.setdefault(int(track_id), TrackSide(seconds))
                if track.observe(side, seconds):
                    crossings.append(Crossing(
                        observed_at=start + timedelta(seconds=track.candidate_at),
                        direction="enter_zone" if side == "inside" else "exit_zone",
                        evidence=encode_annotated_frame(
                            batch=batch, frame=frame, class_mask=mask, jpeg_quality=settings.jpeg_quality
                        ),
                    ))
    finally:
        video.capture.release()
    if samples == 0 or (samples < 2 and end - start >= timedelta(seconds=2)):
        raise RecordingDecodeError(f"Hikvision recording produced {samples} timestamped sample(s)")
    return samples, crossings
