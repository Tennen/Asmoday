from base64 import b64encode
from dataclasses import asdict
from datetime import UTC, datetime
from typing import TYPE_CHECKING, Any

from vision_service.contracts import (
    EvidenceCallbackPayload,
    EvidenceCapture,
    EventCallbackPayload,
    EventRecord,
    RuntimeStatusPayload,
    SyncRequest,
    ZoneUpdateCallbackPayload,
    ZoneUpdateRecord,
)
from vision_service.runtime.events import RuleEvent, RuleZoneUpdate

if TYPE_CHECKING:
    from vision_service.vision.pipeline import WorkerSnapshot
    from vision_service.vision.stream import StreamSnapshot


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


def build_runtime_status(
    *,
    desired_state: SyncRequest | None,
    last_runtime_error: str | None,
    last_delivery_error: str | None,
    workers: list["WorkerSnapshot"],
    streams: list["StreamSnapshot"],
    service_version: str,
    recording: dict[str, Any] | None,
) -> RuntimeStatusPayload:
    if desired_state is None:
        return RuntimeStatusPayload(
            status="stopped",
            message="awaiting websocket configuration from Gateway",
            service_version=service_version,
            reported_at=datetime.now(tz=UTC),
            runtime={"configured_rules": 0, "enabled_rules": 0, "active_streams": 0},
        )

    active_streams = sum(stream.state in {"starting", "running"} for stream in streams)
    error = (
        last_runtime_error
        or (recording or {}).get("snapshot_error")
        or last_delivery_error
        or next(
            (snapshot.last_error or "one or more workers are degraded"
             for snapshot in workers if snapshot.state == "degraded" or snapshot.last_error),
            None,
        )
        or next(
            (snapshot.last_error or "one or more streams are degraded"
             for snapshot in streams if snapshot.state == "degraded" or snapshot.last_error),
            None,
        )
    )
    if not desired_state.recognition_enabled:
        status, message = "stopped", "recognition disabled by Gateway"
    elif error:
        status, message = "degraded", error
    else:
        status = "healthy"
        message = f"tracking {len(streams)} stream(s) across {len(workers)} rule(s)"

    runtime = {
        "configured_rules": len(desired_state.rules),
        "enabled_rules": sum(rule.enabled for rule in desired_state.rules),
        "active_streams": active_streams,
        "last_delivery_error": last_delivery_error,
        "workers": [asdict(snapshot) for snapshot in workers],
    }
    if recording is not None:
        runtime["recording"] = recording
    return RuntimeStatusPayload(
        status=status,
        message=message,
        service_version=service_version,
        reported_at=datetime.now(tz=UTC),
        runtime=runtime,
    )
