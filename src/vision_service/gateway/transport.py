import asyncio
from uuid import uuid4
from typing import Protocol

from fastapi import WebSocket

from vision_service.contracts import (
    EvidenceCallbackPayload,
    EventCallbackPayload,
    RuntimeStatusPayload,
    ZoneUpdateCallbackPayload,
)


class GatewayTransportError(RuntimeError):
    pass


class GatewayTransport(Protocol):
    async def send_status(self, payload: RuntimeStatusPayload) -> None: ...

    async def send_events(self, payload: EventCallbackPayload) -> None: ...

    async def send_zone_updates(self, payload: ZoneUpdateCallbackPayload) -> None: ...

    async def send_evidence(self, payload: EvidenceCallbackPayload) -> None: ...

    async def send_confirmed(self, kind: str, payload: EventCallbackPayload | EvidenceCallbackPayload) -> None: ...


class GatewayWebSocketTransport:
    def __init__(self, websocket: WebSocket) -> None:
        self._websocket = websocket
        self._send_lock = asyncio.Lock()
        self._confirmations: dict[str, asyncio.Future[str | None]] = {}

    async def send_hello(self, payload: dict[str, object]) -> None:
        await self.send_message(type="hello", payload=payload)

    async def send_error(
        self,
        *,
        code: str,
        message: str,
        request_id: str | None = None,
    ) -> None:
        await self.send_message(
            type="error",
            request_id=request_id,
            payload={
                "code": code,
                "message": message,
            },
        )

    async def send_message(
        self,
        *,
        type: str,
        payload: dict[str, object] | None = None,
        request_id: str | None = None,
    ) -> None:
        message: dict[str, object] = {"type": type}
        if request_id is not None:
            message["request_id"] = request_id
        if payload is not None:
            message["payload"] = payload

        async with self._send_lock:
            try:
                await self._websocket.send_json(message)
            except Exception as exc:  # noqa: BLE001
                raise GatewayTransportError(str(exc)) from exc

    async def send_status(self, payload: RuntimeStatusPayload) -> None:
        await self.send_message(
            type="runtime_status",
            payload=payload.model_dump(mode="json", exclude_none=True),
        )

    async def send_events(self, payload: EventCallbackPayload) -> None:
        await self.send_message(
            type="rule_events",
            payload=payload.model_dump(mode="json", exclude_none=True),
        )

    async def send_zone_updates(self, payload: ZoneUpdateCallbackPayload) -> None:
        await self.send_message(
            type="rule_zone_updates",
            payload=payload.model_dump(mode="json", exclude_none=True),
        )

    async def send_evidence(self, payload: EvidenceCallbackPayload) -> None:
        await self.send_message(
            type="evidence",
            payload=payload.model_dump(mode="json", exclude_none=True),
        )


    async def send_confirmed(self, kind: str, payload: EventCallbackPayload | EvidenceCallbackPayload) -> None:
        request_id = f"telemetry-{uuid4()}"
        confirmation = asyncio.get_running_loop().create_future()
        self._confirmations[request_id] = confirmation
        try:
            await self.send_message(
                type=kind,
                request_id=request_id,
                payload=payload.model_dump(mode="json", exclude_none=True),
            )
            try:
                failure = await asyncio.wait_for(confirmation, timeout=15)
            except TimeoutError as exc:
                raise GatewayTransportError(f"Gateway did not confirm {kind}") from exc
            if failure:
                raise GatewayTransportError(f"Gateway rejected {kind}: {failure}")
        finally:
            self._confirmations.pop(request_id, None)

    def confirm(self, request_id: str | None, error: str | None) -> None:
        future = self._confirmations.get(request_id) if request_id else None
        if future is not None and not future.done():
            future.set_result(error)
