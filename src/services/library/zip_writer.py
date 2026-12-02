"""The file of a zip export: entries stored as they are, names that never collide, and the manifest.

An original is already compressed (a JPEG, a HEIC), so every entry is stored uncompressed
(``ZIP_STORED``) and the bytes of an original reach the file unchanged. Python's ``zipfile`` writes an
entry from a stream (``ZipFile.open(info, 'w')``) and switches to ZIP64 when an entry or the archive
needs it (https://docs.python.org/3/library/zipfile.html); an entry whose size is known is given in
``ZipInfo.file_size`` so the library chooses ZIP64 itself, and one that may pass 2 GiB asks for it.

A ``ZipInfo`` is stored by default (``compress_type`` ``ZIP_STORED``) and the archive is opened with
``ZIP_STORED`` too. The writer is synchronous and not thread safe: the job calls it from one worker thread at a time.
"""

from __future__ import annotations

import datetime as dt
import json
import posixpath
import re
import shutil
import zipfile
from typing import TYPE_CHECKING, Any, Final


if TYPE_CHECKING:
    from collections.abc import Iterable
    from pathlib import Path
    from typing import BinaryIO

COPY_BLOCK: Final = 1024 * 1024
"""Bytes read from an original and written to the zip at a time."""
_ZIP64_ABOVE: Final = 2**31
MANIFEST_NAME: Final = 'manifest.json'
_UNSAFE: Final = re.compile(r'[\x00-\x1f\x7f/\\]')
_MIN_ZIP_YEAR: Final = 1980


def entry_name(raw: str) -> str:
    """A file name for an entry: the last part of ``raw`` with no separator or control character.

    A zip entry named ``../x`` would leave the folder it is extracted to, so only a bare file name is
    ever used."""
    last = posixpath.basename(raw.replace('\\', '/'))
    return _UNSAFE.sub('_', last).strip().strip('.') or 'photo'


class UniqueNames:
    """Hands out entry names so no two are the same, compared without regard to case (a zip is often
    extracted on a system that does not tell ``A.jpg`` from ``a.jpg``): the second ``a.jpg`` is
    ``a (2).jpg``, the third ``a (3).jpg``."""

    def __init__(self, reserved: Iterable[str] = ()) -> None:
        self._used = {n.lower() for n in reserved}

    def take(self, raw: str) -> str:
        name = entry_name(raw)
        stem, ext = posixpath.splitext(name)
        candidate, n = name, 1
        while candidate.lower() in self._used:
            n += 1
            candidate = f'{stem} ({n}){ext}'
        self._used.add(candidate.lower())
        return candidate

    def take_exact(self, name: str) -> str:
        """``name`` as it is, for a file named after another entry (its sidecar)."""
        self._used.add(name.lower())
        return name


class ZipWriter:
    """One zip file written entry by entry, every entry stored."""

    def __init__(self, path: Path) -> None:
        self._zip = zipfile.ZipFile(path, mode='w', compression=zipfile.ZIP_STORED, allowZip64=True)
        self._stamp = _zip_time(dt.datetime.now(dt.UTC))

    def add_stream(self, name: str, source: BinaryIO, size: int) -> int:
        """Write the bytes of ``source`` as entry ``name``; ``size`` is the length they are expected to have
        (the entry is opened for it). Returns the bytes written."""
        info = zipfile.ZipInfo(name, date_time=self._stamp)
        info.external_attr = 0o644 << 16
        info.file_size = size
        with self._zip.open(info, 'w', force_zip64=size >= _ZIP64_ABOVE) as out:
            shutil.copyfileobj(source, out, COPY_BLOCK)
        return info.file_size

    def add_bytes(self, name: str, data: bytes) -> None:
        info = zipfile.ZipInfo(name, date_time=self._stamp)
        info.external_attr = 0o644 << 16
        self._zip.writestr(info, data)

    def names(self) -> list[str]:
        return self._zip.namelist()

    def close(self) -> None:
        self._zip.close()


def manifest_bytes(body: dict[str, Any]) -> bytes:
    """The manifest of a zip as the JSON it holds: what was packed, and what was left out and why."""
    return json.dumps(body, indent=2, ensure_ascii=False, sort_keys=True).encode('utf-8')


def _zip_time(moment: dt.datetime) -> tuple[int, int, int, int, int, int]:
    year = max(moment.year, _MIN_ZIP_YEAR)
    return (year, moment.month, moment.day, moment.hour, moment.minute, moment.second)
