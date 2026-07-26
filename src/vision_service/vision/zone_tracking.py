from dataclasses import dataclass
from datetime import datetime
from math import sqrt
from typing import Any

import numpy as np

from vision_service.contracts import (
    EntityDescriptor,
    NormalizedBoundingBox,
    VisionRule,
    ZoneRect,
    ZoneTrackingDelta,
)
from vision_service.runtime.events import RuleZoneUpdate
from vision_service.settings import Settings
from vision_service.vision.entities import (
    build_detection_box,
    entity_descriptor_for_detection,
)


@dataclass(slots=True, frozen=True)
class ZoneTrackedDetection:
    track_id: int
    center_x: float
    center_y: float
    entity: EntityDescriptor
    confidence: float | None
    box: NormalizedBoundingBox


@dataclass(slots=True)
class _ZoneTrackingAnchor:
    track_id: int
    center_x: float
    center_y: float
    observed_at: datetime


class ZoneMovementTracker:
    def __init__(self, *, settings: Settings) -> None:
        self._settings = settings
        self._anchor: _ZoneTrackingAnchor | None = None
        self._lost_frames = 0
        self._pending_direction: tuple[int, int] | None = None
        self._pending_frames = 0

    def reset(self) -> None:
        self._anchor = None
        self._lost_frames = 0
        self._pending_direction = None
        self._pending_frames = 0

    def observe(
        self,
        *,
        rule: VisionRule,
        detections: Any,
        frame: np.ndarray[Any, Any],
        labels: dict[int, str],
        default_entity: EntityDescriptor | None,
        observed_at: datetime,
    ) -> RuleZoneUpdate | None:
        if not rule.zone_tracking.enabled:
            self.reset()
            return None

        tracks = tracked_detections(
            detections=detections,
            frame=frame,
            labels=labels,
            default_entity=default_entity,
        )
        if not tracks:
            self._observe_missing_anchor()
            return None

        if self._anchor is None:
            self._anchor = self._select_anchor(
                rule=rule,
                tracks=tracks,
                observed_at=observed_at,
            )
            return None

        tracked = next(
            (item for item in tracks if item.track_id == self._anchor.track_id),
            None,
        )
        if tracked is None:
            self._observe_missing_anchor()
            return None

        self._lost_frames = 0
        delta_x = tracked.center_x - self._anchor.center_x
        delta_y = tracked.center_y - self._anchor.center_y
        if _distance(delta_x, delta_y) < self._settings.zone_tracking_min_shift_ratio:
            self._pending_direction = None
            self._pending_frames = 0
            return None

        direction = (
            _direction(delta_x, self._settings.zone_tracking_min_shift_ratio),
            _direction(delta_y, self._settings.zone_tracking_min_shift_ratio),
        )
        if direction == self._pending_direction:
            self._pending_frames += 1
        else:
            self._pending_direction = direction
            self._pending_frames = 1

        if self._pending_frames < self._settings.zone_tracking_confirm_frames:
            return None

        shifted_zone = shift_zone(zone=rule.zone, delta_x=delta_x, delta_y=delta_y)
        actual_delta = ZoneTrackingDelta(
            x=shifted_zone.x - rule.zone.x,
            y=shifted_zone.y - rule.zone.y,
        )
        self._anchor = _ZoneTrackingAnchor(
            track_id=tracked.track_id,
            center_x=tracked.center_x,
            center_y=tracked.center_y,
            observed_at=observed_at,
        )
        self._pending_direction = None
        self._pending_frames = 0

        if _distance(actual_delta.x, actual_delta.y) <= 0:
            return None

        return RuleZoneUpdate(
            rule_id=rule.id,
            camera_device_id=rule.camera.device_id,
            observed_at=observed_at,
            track_id=str(tracked.track_id),
            entity=tracked.entity,
            confidence=tracked.confidence,
            delta=actual_delta,
            previous_zone=rule.zone,
            zone=shifted_zone,
            metadata={
                "source": "yolo_track",
                "coordinate_space": "normalized_xywh",
                "raw_entity_delta": {
                    "x": delta_x,
                    "y": delta_y,
                },
                "anchor": {
                    "track_id": str(tracked.track_id),
                    "observed_at": self._anchor.observed_at.isoformat(),
                },
                "detection": tracked.box.model_dump(mode="json"),
            },
        )

    def _select_anchor(
        self,
        *,
        rule: VisionRule,
        tracks: list[ZoneTrackedDetection],
        observed_at: datetime,
    ) -> _ZoneTrackingAnchor | None:
        in_zone = [
            track
            for track in tracks
            if zone_contains(rule.zone, track.center_x, track.center_y)
        ]
        if not in_zone:
            return None
        selected = max(
            in_zone,
            key=lambda track: (
                track.confidence if track.confidence is not None else 0.0,
                -track.track_id,
            ),
        )
        return _ZoneTrackingAnchor(
            track_id=selected.track_id,
            center_x=selected.center_x,
            center_y=selected.center_y,
            observed_at=observed_at,
        )

    def _observe_missing_anchor(self) -> None:
        if self._anchor is None:
            return
        self._lost_frames += 1
        if self._lost_frames >= self._settings.zone_tracking_lost_frames:
            self.reset()


def tracked_detections(
    *,
    detections: Any,
    frame: np.ndarray[Any, Any],
    labels: dict[int, str],
    default_entity: EntityDescriptor | None,
) -> list[ZoneTrackedDetection]:
    if len(detections) == 0 or detections.tracker_id is None:
        return []

    frame_height, frame_width = frame.shape[:2]
    class_ids = detections.class_id
    confidences = detections.confidence
    tracks: list[ZoneTrackedDetection] = []

    for index, (bounding_box, tracker_id) in enumerate(
        zip(detections.xyxy, detections.tracker_id)
    ):
        if tracker_id is None:
            continue
        left, top, right, bottom = (float(value) for value in bounding_box)
        entity = entity_descriptor_for_detection(
            class_id=int(class_ids[index]) if class_ids is not None else None,
            labels=labels,
            default_entity=default_entity,
        )
        tracks.append(
            ZoneTrackedDetection(
                track_id=int(tracker_id),
                center_x=((left + right) / 2.0) / frame_width,
                center_y=((top + bottom) / 2.0) / frame_height,
                entity=entity,
                confidence=float(confidences[index]) if confidences is not None else None,
                box=build_detection_box(
                    left=left,
                    top=top,
                    right=right,
                    bottom=bottom,
                    frame_width=frame_width,
                    frame_height=frame_height,
                ),
            )
        )
    return tracks


def shift_zone(*, zone: ZoneRect, delta_x: float, delta_y: float) -> ZoneRect:
    return ZoneRect(
        x=_clamp(zone.x + delta_x, 0.0, 1.0 - zone.width),
        y=_clamp(zone.y + delta_y, 0.0, 1.0 - zone.height),
        width=zone.width,
        height=zone.height,
    )


def zone_contains(zone: ZoneRect, center_x: float, center_y: float) -> bool:
    return (
        zone.x <= center_x <= zone.x + zone.width
        and zone.y <= center_y <= zone.y + zone.height
    )


def _clamp(value: float, lower: float, upper: float) -> float:
    return max(lower, min(upper, value))


def _distance(delta_x: float, delta_y: float) -> float:
    return sqrt((delta_x * delta_x) + (delta_y * delta_y))


def _direction(delta: float, threshold: float) -> int:
    if delta > threshold:
        return 1
    if delta < -threshold:
        return -1
    return 0
