import logging
import os
import plistlib
import re
import shutil
import subprocess
from collections.abc import Iterator
from datetime import date, datetime, timedelta
from filecmp import cmp
from pathlib import Path
from tempfile import NamedTemporaryFile
from threading import Event, Thread
from typing import Self

from vision_service.settings import Settings

SNAPSHOT_NAME = re.compile(r"(?:[01]\d|2[0-3])-[0-5]\d[+-]\d{4}\.jpg")
logger = logging.getLogger(__name__)


def day_folders(root: Path) -> Iterator[tuple[date, Path]]:
    if not root.exists():
        return
    for folder in sorted(root.iterdir()):
        if not folder.is_dir() or folder.is_symlink():
            continue
        try:
            day = date.fromisoformat(folder.name)
        except ValueError:
            continue
        if folder.name == day.isoformat():
            yield day, folder


def snapshots(folder: Path) -> Iterator[Path]:
    for path in sorted(folder.iterdir()):
        if SNAPSHOT_NAME.fullmatch(path.name) and path.is_file() and not path.is_symlink():
            yield path


def move_snapshot(source: Path, target: Path) -> None:
    try:
        with source.open("rb") as original, NamedTemporaryFile(
            dir=target.parent, prefix=".archive-"
        ) as pending:
            shutil.copyfileobj(original, pending)
            pending.flush()
            os.fsync(pending.fileno())
            os.link(pending.name, target)
    except FileExistsError:
        if target.is_symlink() or not cmp(source, target, shallow=False):
            raise
    source.unlink()


def retention_cutoff(today: date, keep_days: int) -> date:
    return today - timedelta(days=keep_days - 1)


def expire_snapshots(root: Path, oldest_kept: date) -> int:
    expired = 0
    for day, folder in day_folders(root):
        if day >= oldest_kept:
            continue
        for image in snapshots(folder):
            try:
                image.unlink()
            except FileNotFoundError:
                continue
            expired += 1
        if not any(folder.iterdir()):
            folder.rmdir()
    return expired


def archive(spool: Path, destination: Path, now: datetime, keep_days: int) -> tuple[int, int]:
    today = now.date()
    oldest_kept = retention_cutoff(today, keep_days)
    current_filename = now.strftime("%H-%M%z.jpg")
    moved = 0
    for day, folder in day_folders(spool):
        if day < oldest_kept:
            continue
        for source in snapshots(folder):
            if day == today and source.name == current_filename:
                continue
            target_day = destination / folder.name
            target_day.mkdir(mode=0o700, exist_ok=True)
            if target_day.is_symlink():
                raise ValueError(f"archive date path is a symlink: {target_day}")
            try:
                move_snapshot(source, target_day / source.name)
            except FileNotFoundError:
                # Local expiry may have advanced during a long archive pass.
                if source.exists():
                    raise
                continue
            moved += 1

    return moved, expire_snapshots(destination, oldest_kept)


def ensure_archive_directory(directory: Path, volume_uuid: str) -> Path:
    destination = directory.resolve()
    volume = next((parent for parent in destination.parents if parent.is_mount()), None)
    if volume is None:
        raise RuntimeError(f"no mounted volume found for {destination}")
    volume_info = plistlib.loads(subprocess.check_output(
        ["/usr/sbin/diskutil", "info", "-plist", str(volume)], timeout=15,
    ))
    if volume_info.get("VolumeUUID", "").upper() != volume_uuid.upper():
        raise RuntimeError(f"configured archive disk is not mounted at {volume}")
    destination.mkdir(mode=0o700, parents=True, exist_ok=True)
    return destination


class SnapshotArchive:
    def __init__(
        self,
        spool: Path,
        destination: Path | None,
        volume_uuid: str | None,
        keep_days: int,
    ) -> None:
        self._spool = spool
        self._destination = destination
        self._volume_uuid = volume_uuid
        self._keep_days = keep_days
        self._stop = Event()

    @classmethod
    def for_settings(cls, settings: Settings) -> Self | None:
        spool = settings.minute_snapshot_directory
        if spool is None:
            return None
        destination = settings.minute_snapshot_archive_directory
        volume_uuid = settings.minute_snapshot_archive_volume_uuid
        if destination is not None and not volume_uuid:
            logger.error("snapshot archive requires an archive volume UUID")
            destination = None
        return cls(spool, destination, volume_uuid, settings.minute_snapshot_archive_keep_days)

    def start(self) -> None:
        # A macOS permission prompt can block access to a removable volume.
        # Keep local expiry independent of archive I/O.
        Thread(target=self._run_local_expiry, name="snapshot-retention", daemon=True).start()
        if self._destination is not None and self._volume_uuid is not None:
            logger.info("starting minute snapshot archive directory=%s", self._destination)
            Thread(
                target=self._run_archive,
                args=(self._destination, self._volume_uuid),
                name="snapshot-archive",
                daemon=True,
            ).start()

    def stop(self) -> None:
        self._stop.set()

    def _run_local_expiry(self) -> None:
        while not self._stop.is_set():
            oldest_kept = retention_cutoff(datetime.now().astimezone().date(), self._keep_days)
            try:
                expired = expire_snapshots(self._spool, oldest_kept)
                logger.info("minute snapshot local retention cutoff=%s expired=%d", oldest_kept, expired)
            except OSError as error:
                logger.warning("minute snapshot local retention failed: %s", error)
            self._wait_for_next_hour()

    def _run_archive(self, directory: Path, volume_uuid: str) -> None:
        while not self._stop.is_set():
            try:
                destination = ensure_archive_directory(directory, volume_uuid)
                moved, expired = archive(
                    self._spool, destination, datetime.now().astimezone(), self._keep_days
                )
                logger.info("minute snapshot archive moved=%d expired=%d", moved, expired)
            except (OSError, RuntimeError, ValueError, subprocess.SubprocessError) as error:
                logger.warning("minute snapshot archive failed: %s", error)
            self._wait_for_next_hour()

    def _wait_for_next_hour(self) -> None:
        now = datetime.now().astimezone()
        self._stop.wait(3600 - (now.minute * 60 + now.second + now.microsecond / 1_000_000))
