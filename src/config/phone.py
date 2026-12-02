"""The phone upload service's settings (chapter 16, INTERFACE section 12).

``OP_PHONE_UPLOAD_MAX_BYTES`` defaults to the served ingest limit of one file (``MAX_FILE_SIZE_MB``): the
phone is refused at creation with the same number the upload dialog shows. ``OP_PHONE_UPLOAD_EXPIRE_H``
is how long an unfinished upload may sit before the daily sweep removes it. ``OP_PHONE_UPLOAD_ROOT`` is
the folder tusd writes to and the Rust front's ``adopt_upload`` reads from; it is on the same volume as
the landing folder, so the move is a rename.
"""

from __future__ import annotations

from pathlib import Path

from src.config.env import EnvError, env_int, env_str
from src.config.settings import get_settings


UPLOAD_MAX_BYTES_VAR = 'OP_PHONE_UPLOAD_MAX_BYTES'
UPLOAD_EXPIRE_H_VAR = 'OP_PHONE_UPLOAD_EXPIRE_H'
UPLOAD_ROOT_VAR = 'OP_PHONE_UPLOAD_ROOT'
DEFAULT_UPLOAD_ROOT = '/data/store/phone-uploads'
DEFAULT_EXPIRE_H = 72
MAX_EXPIRE_H = 24 * 365


def upload_max_bytes() -> int:
    """The largest file a phone may upload, in bytes. ``0`` or unset is the served ingest limit."""
    value = env_int(UPLOAD_MAX_BYTES_VAR, 0, minimum=0)
    return value or get_settings().max_file_size_bytes


def upload_expire_hours() -> int:
    """Hours after which an unfinished upload is removed (default 72)."""
    return env_int(UPLOAD_EXPIRE_H_VAR, DEFAULT_EXPIRE_H, minimum=1, maximum=MAX_EXPIRE_H)


def upload_root() -> Path:
    """The folder of tusd's files; an absolute path."""
    raw = env_str(UPLOAD_ROOT_VAR, DEFAULT_UPLOAD_ROOT).strip()
    path = Path(raw)
    if not path.is_absolute() or '..' in path.parts:
        raise EnvError(UPLOAD_ROOT_VAR, raw, 'expected an absolute path with no ..')
    return path
