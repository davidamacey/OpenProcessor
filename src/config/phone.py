"""The phone upload service's settings (chapter 16, INTERFACE section 12).

``OP_PHONE_UPLOAD_MAX_BYTES`` defaults to the served ingest limit of one file (``MAX_FILE_SIZE_MB``): the
phone is refused at creation with the same number the upload dialog shows.
"""

from __future__ import annotations

from src.config.env import env_int
from src.config.settings import get_settings


UPLOAD_MAX_BYTES_VAR = 'OP_PHONE_UPLOAD_MAX_BYTES'


def upload_max_bytes() -> int:
    """The largest file a phone may upload, in bytes. ``0`` or unset is the served ingest limit."""
    value = env_int(UPLOAD_MAX_BYTES_VAR, 0, minimum=0)
    return value or get_settings().max_file_size_bytes
