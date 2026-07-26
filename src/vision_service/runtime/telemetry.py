from base64 import b64encode

from vision_service.contracts import (
    EvidenceCallbackPayload,
    EvidenceCapture,
    EventCallbackPayload,
    EventRecord,
    ZoneUpdateCallbackPayload,
    ZoneUpdateRecord,
)
from vision_service.runtime.events import RuleEvent, RuleZoneUpdate


def build_event_callback_payload(
    *,
    event: RuleEvent,
    event_id: str,
) -> EventCallbackPayload:
    return EventCallbackPayload(
        events=[
            EventRecord(
                event_id=event_id,
                rule_id=event.rule_id,
                camera_device_id=event.camera_device_id,
                status=event.status,
                observed_at=event.observed_at,
                dwell_seconds=event.dwell_seconds,
                entity_value=event.entity_value,
                key_entity_id=event.key_entity_id,
                entities=list(event.entities) or None,
                metadata=event.metadata or None,
            )
        ]
    )


def build_zone_update_callback_payload(
    *,
    update: RuleZoneUpdate,
    update_id: str,
) -> ZoneUpdateCallbackPayload:
    return ZoneUpdateCallbackPayload(
        updates=[
            ZoneUpdateRecord(
                update_id=update_id,
                rule_id=update.rule_id,
                camera_device_id=update.camera_device_id,
                observed_at=update.observed_at,
                track_id=update.track_id,
                entity=update.entity,
                confidence=update.confidence,
                delta=update.delta,
                previous_zone=update.previous_zone,
                zone=update.zone,
                metadata=update.metadata or None,
            )
        ]
    )


def build_evidence_callback_payload(
    *,
    event: RuleEvent,
    event_id: str,
) -> EvidenceCallbackPayload | None:
    if not event.evidence:
        return None

    return EvidenceCallbackPayload(
        captures=[
            EvidenceCapture(
                capture_id=f"{event_id}:{capture.phase}",
                event_id=event_id,
                rule_id=event.rule_id,
                camera_device_id=event.camera_device_id,
                phase=capture.phase,
                captured_at=capture.captured_at,
                content_type="image/jpeg",
                image_base64=b64encode(capture.image_bytes).decode("ascii"),
                metadata=capture.metadata or None,
            )
            for capture in event.evidence
        ]
    )
