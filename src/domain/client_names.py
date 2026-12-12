"""The file name an uploader sends with a photo (a phone's ``OP-Name``, the asset's original file name).

It is only a name to show, never a path: UTF-8, at most :data:`MAX_NAME_BYTES` bytes (the limit of a file name on
the common file systems), no path separator and no control character. It is stored under :data:`CLIENT_NAME_KEY`
of ``photos.client_metadata`` and served as the photo's file name.
"""

from __future__ import annotations

import unicodedata
from typing import Final


CLIENT_NAME_KEY: Final = 'file_name'
"""The key of ``photos.client_metadata`` that holds the uploaded file name."""
MAX_NAME_BYTES: Final = 255
REPLACEMENT: Final = '\ufffd'


def read_client_name(raw: str) -> str | None:
    """``raw`` as the name to keep (NFC, so one spelling per name), ``None`` for no name.

    Raises:
        ValueError: not valid UTF-8, more than :data:`MAX_NAME_BYTES` bytes of it, a path separator, a control
            character, or a name of dots only.
    """
    name = unicodedata.normalize('NFC', raw.strip())
    if not name:
        return None
    try:
        size = len(name.encode('utf-8'))
    except UnicodeEncodeError as exc:
        msg = 'a file name is UTF-8'
        raise ValueError(msg) from exc
    if REPLACEMENT in name:
        # a header that carried bytes which are not UTF-8 reaches the hook with each of them replaced by U+FFFD
        msg = 'a file name is valid UTF-8'
        raise ValueError(msg)
    if size > MAX_NAME_BYTES:
        msg = f'a file name is at most {MAX_NAME_BYTES} bytes'
        raise ValueError(msg)
    if '/' in name or '\\' in name:
        msg = 'a file name holds no path separator'
        raise ValueError(msg)
    if any(unicodedata.category(c) == 'Cc' for c in name) or set(name) == {'.'}:
        msg = 'a file name holds no control character and is not only dots'
        raise ValueError(msg)
    return name
