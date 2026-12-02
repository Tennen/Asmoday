from datetime import datetime
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import Self

from pydantic import BaseModel, Field

Clip = tuple[datetime, datetime]


class RecordingGap(BaseModel):
    start: datetime
    end: datetime
    error: str


class RecordingWindow(BaseModel):
    end: datetime
    clips: list[Clip]
    next_clip: int = 0
    media_attempts: int = 0


class Checkpoint(BaseModel):
    start_at: datetime
    cursor: datetime
    last_crossing: datetime | None = None
    window: RecordingWindow | None = None
    gaps: list[RecordingGap] = Field(default_factory=list)

    @classmethod
    def read(cls, path: Path, start_at: datetime) -> Self:
        if not path.exists():
            return cls(start_at=start_at, cursor=start_at)
        checkpoint = cls.model_validate_json(path.read_text())
        if checkpoint.start_at != start_at:
            raise RuntimeError("recording start time differs from the saved checkpoint")
        return checkpoint

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, mode=0o700, exist_ok=True)
        temp_path: Path | None = None
        try:
            with NamedTemporaryFile(mode="w", dir=path.parent, prefix=".checkpoint-", delete=False) as temp:
                temp_path = Path(temp.name)
                temp.write(self.model_dump_json())
            temp_path.replace(path)
        finally:
            if temp_path is not None:
                temp_path.unlink(missing_ok=True)
