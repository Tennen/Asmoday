import re
import shutil
import stat
from collections.abc import Iterator
from contextlib import asynccontextmanager
from datetime import datetime, timedelta
from pathlib import Path
from urllib.parse import quote, urlsplit

import httpx

from vision_service.recording.program_stream import ALIGNED_FILE_PREFIX

MAX_CLIP = timedelta(minutes=2)
MIN_EXPORT_DURATION = timedelta(seconds=8)
CLIP_OVERLAP = timedelta(seconds=4)
MEDIA_NAME = re.compile(r"[0-9a-f-]{36}\.(?:jpg|mp4)")
TEMP_VIDEO_NAME = re.compile(re.escape(ALIGNED_FILE_PREFIX) + r"[a-z0-9_]+\.mpg")
EXPORT_JOB_NAME = re.compile(r"\.export-[0-9]+")
EXPORT_EXPIRY = timedelta(hours=2)


class HikvisionMediaError(RuntimeError):
    def __init__(self, action: str, status: int, detail: str) -> None:
        super().__init__(f"{action} failed (HTTP {status}): {detail}")
        recording_error = action == "hikvision_export_recording" and status == 502
        self.empty_export = recording_error and "Hikvision media export produced an empty file" in detail
        self.clip_failure = self.empty_export or (
            recording_error and "HCNetSDK recording download failed (position=" in detail
        )


class HikvisionMedia:
    def __init__(self, gateway_url: str, device_id: str, spool: Path) -> None:
        url = urlsplit(gateway_url)
        if (
            url.scheme != "http"
            or url.hostname not in {"127.0.0.1", "::1"}
            or url.path not in {"", "/"}
            or url.username is not None
            or url.query
            or url.fragment
        ):
            raise ValueError("Hikvision media requires a loopback HTTP gateway URL")
        self._url = f"{gateway_url.rstrip('/')}/api/v1/devices/{quote(device_id, safe='')}/commands"
        self._spool = spool.expanduser().resolve()

    async def _command(self, action: str, timeout: float, **params) -> dict:
        async with httpx.AsyncClient(timeout=timeout, trust_env=False) as client:
            response = await client.post(
                self._url,
                headers={"X-Actor": "agent"},
                json={"action": action, "params": params},
            )
        if response.is_error:
            raise HikvisionMediaError(action, response.status_code, response.text[:1000])
        result = response.json()["result"]
        if not result["accepted"]:
            raise RuntimeError(f"Hikvision command {action} was declined")
        return result["payload"]

    async def list_clips(self, start: datetime, end: datetime) -> list[tuple[datetime, datetime]]:
        day = start.date()
        last_day = (end - timedelta(seconds=1)).date()
        records = []
        while day <= last_day:
            payload = await self._command("list_recordings", 30, date=day.isoformat())
            records.extend(payload["recordings"])
            day += timedelta(days=1)
        return list(clip_ranges(records, start, end))

    def cleanup_stale_exports(self, now: float) -> None:
        cutoff = now - EXPORT_EXPIRY.total_seconds()
        for path in self._spool.glob("*"):
            try:
                info = path.lstat()
                if info.st_mtime >= cutoff:
                    continue
                if stat.S_ISDIR(info.st_mode) and EXPORT_JOB_NAME.fullmatch(path.name):
                    shutil.rmtree(path)
                elif stat.S_ISREG(info.st_mode) and (
                    MEDIA_NAME.fullmatch(path.name) or TEMP_VIDEO_NAME.fullmatch(path.name)
                ):
                    path.unlink()
            except FileNotFoundError:
                continue

    @asynccontextmanager
    async def export(self, *, suffix: str, start: datetime | None = None, end: datetime | None = None):
        if start is None:
            result = await self._command("hikvision_capture_jpeg", 20)
        else:
            if end is None:
                raise ValueError("recording export requires an end time")
            result = await self._command(
                "hikvision_export_recording", 250, start=start.isoformat(), end=end.isoformat()
            )
        name = result["file"]
        if not MEDIA_NAME.fullmatch(name) or not name.endswith(suffix):
            raise RuntimeError("Hikvision returned an invalid media filename")
        path = self._spool / name
        try:
            if path.is_symlink() or not path.is_file() or path.stat().st_size != result["size"]:
                raise RuntimeError("Hikvision export is missing or incomplete")
            yield path
        finally:
            path.unlink(missing_ok=True)


def clip_ranges(
    records: list[dict], start: datetime, end: datetime
) -> Iterator[tuple[datetime, datetime]]:
    candidates = sorted(
        (max(start, datetime.fromisoformat(item["start"])),
         min(end, datetime.fromisoformat(item["end"])))
        for item in records
    )
    merged: list[tuple[datetime, datetime]] = []
    for left, right in candidates:
        if right <= left:
            continue
        if merged and left <= merged[-1][1]:
            merged[-1] = (merged[-1][0], max(merged[-1][1], right))
        else:
            merged.append((left, right))

    for left, right in merged:
        while right - left > MAX_CLIP:
            yield left, left + MAX_CLIP
            left += MAX_CLIP - CLIP_OVERLAP
        if right - left >= timedelta(seconds=1):
            yield left, right
