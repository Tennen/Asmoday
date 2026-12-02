from datetime import date, datetime, timedelta
from threading import Event

from vision_service.runtime import snapshot_archive


SHOT = "08-15+0800.jpg"


def test_snapshot_expiry_keeps_seven_calendar_days_and_other_files(tmp_path):
    today = date(2026, 12, 2)
    for day in (today - timedelta(days=7), today - timedelta(days=6), today):
        folder = tmp_path / day.isoformat()
        folder.mkdir()
        (folder / SHOT).write_bytes(b"snapshot")
    unrelated = tmp_path / "2026-11-25" / "keep.txt"
    unrelated.write_text("unrelated")
    (tmp_path / "2026-11-24").symlink_to(tmp_path / "2026-11-26", target_is_directory=True)

    cutoff = snapshot_archive.retention_cutoff(today, 7)
    assert cutoff == date(2026, 11, 26)
    assert snapshot_archive.expire_snapshots(tmp_path, cutoff) == 1
    assert unrelated.is_file()
    assert (tmp_path / "2026-11-26" / SHOT).is_file()
    assert (tmp_path / today.isoformat() / SHOT).is_file()


def test_local_expiry_runs_while_archive_access_is_blocked(tmp_path, monkeypatch):
    spool = tmp_path / "spool"
    day = datetime.now().astimezone().date() - timedelta(days=7)
    old = spool / day.isoformat() / SHOT
    old.parent.mkdir(parents=True)
    old.write_bytes(b"snapshot")

    archive_started = Event()
    release_archive = Event()
    local_expired = Event()
    expire_snapshots = snapshot_archive.expire_snapshots

    def block_archive(directory, volume_uuid):
        archive_started.set()
        release_archive.wait(timeout=5)
        raise OSError("test archive unavailable")

    def expire_after_archive_starts(root, cutoff):
        assert archive_started.wait(timeout=5)
        result = expire_snapshots(root, cutoff)
        local_expired.set()
        return result

    monkeypatch.setattr(snapshot_archive, "ensure_archive_directory", block_archive)
    monkeypatch.setattr(snapshot_archive, "expire_snapshots", expire_after_archive_starts)
    archive = snapshot_archive.SnapshotArchive(spool, tmp_path / "archive", "test", 7)
    archive.start()
    try:
        assert local_expired.wait(timeout=5)
        assert not old.exists()
    finally:
        archive.stop()
        release_archive.set()
