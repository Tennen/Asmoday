import logging
import shutil
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from tempfile import NamedTemporaryFile

logger = logging.getLogger(__name__)

HIKVISION_HEADER = b"IMKH"
HEADER_BYTES = 40
PACK_START = b"\x00\x00\x01\xba"
MAX_PREFIX_BYTES = 1024 * 1024
ALIGNED_FILE_PREFIX = ".aligned-"


def find_pack(data: bytes) -> int:
    offset = data.find(PACK_START, HEADER_BYTES)
    while offset >= 0 and offset + 14 <= len(data):
        # MPEG-2 pack headers begin with 01 and have a marker bit after
        # the first three system-clock bits.
        if data[offset + 4] & 0xC4 == 0x44:
            return offset
        offset = data.find(PACK_START, offset + 4)
    return -1


@contextmanager
def aligned_recording(path: Path) -> Iterator[tuple[Path, bool]]:
    with path.open("rb") as source:
        leading = source.read(HEADER_BYTES + 14)
        if not leading.startswith(HIKVISION_HEADER) or find_pack(leading) == HEADER_BYTES:
            yield path, False
            return

        source.seek(0)
        leading = source.read(MAX_PREFIX_BYTES)
        pack = find_pack(leading)
        if pack <= HEADER_BYTES:
            yield path, False
            return

        # The SDK can prepend a fragment of the preceding pack after the
        # camera header. FFmpeg may then misidentify the video stream.
        with NamedTemporaryFile(dir=path.parent, prefix=ALIGNED_FILE_PREFIX, suffix=".mpg") as repaired:
            repaired.write(leading[:HEADER_BYTES])
            source.seek(pack)
            shutil.copyfileobj(source, repaired)
            repaired.flush()
            logger.info("realigned Hikvision recording, removed %d leading bytes", pack - HEADER_BYTES)
            yield Path(repaired.name), True
