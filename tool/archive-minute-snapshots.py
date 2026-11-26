import argparse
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

SNAPSHOT_NAME = re.compile(r"(?:[01]\d|2[0-3])-[0-5]\d[+-]\d{4}\.jpg")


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


def archive(spool: Path, destination: Path, now: datetime, keep_days: int) -> tuple[int, int]:
    today = now.date()
    current_filename = now.strftime("%H-%M%z.jpg")
    moved = 0
    for day, folder in day_folders(spool):
        for source in snapshots(folder):
            if day == today and source.name == current_filename:
                continue
            target_day = destination / folder.name
            target_day.mkdir(mode=0o700, exist_ok=True)
            if target_day.is_symlink():
                raise ValueError(f"archive date path is a symlink: {target_day}")
            move_snapshot(source, target_day / source.name)
            moved += 1

    oldest_kept = today - timedelta(days=keep_days - 1)
    expired = 0
    for day, folder in day_folders(destination):
        if day >= oldest_kept:
            continue
        for image in snapshots(folder):
            image.unlink()
            expired += 1
        if not any(folder.iterdir()):
            folder.rmdir()
    return moved, expired


def main() -> None:
    parser = argparse.ArgumentParser(description="Move completed minute snapshots to a mounted Mac volume.")
    parser.add_argument("spool", type=Path)
    parser.add_argument("destination", type=Path)
    parser.add_argument("--volume", required=True, type=Path)
    parser.add_argument("--volume-uuid", required=True)
    parser.add_argument("--keep-days", type=int, default=7)
    args = parser.parse_args()
    volume = args.volume.resolve()
    destination = args.destination.resolve()
    if args.keep_days < 1 or destination == volume or not destination.is_relative_to(volume):
        parser.error("use a positive retention period and an archive directory on the volume")
    if not volume.is_mount():
        parser.exit(1, f"Archive volume is not mounted: {volume}\n")
    volume_info = plistlib.loads(subprocess.check_output(
        ["/usr/sbin/diskutil", "info", "-plist", str(volume)], timeout=15,
    ))
    if volume_info.get("VolumeUUID", "").upper() != args.volume_uuid.upper():
        parser.exit(1, f"Archive volume UUID differs: {volume}\n")
    destination.mkdir(mode=0o700, parents=True, exist_ok=True)
    moved, expired = archive(args.spool, destination, datetime.now().astimezone(), args.keep_days)
    print(f"moved={moved} expired={expired}")


if __name__ == "__main__":
    main()
