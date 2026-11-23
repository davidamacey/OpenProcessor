"""The files of an erased photo: the entries a chunk leaves in ``erasure_jobs.pending_files``.

An entry is ``<kind>:<value>``. ``derived:<image id>`` names the photo's crops and thumbnails,
``sidecar:<path under the derived folder>`` its exported sidecar (``INTERFACE.md`` section 7:
``sidecars/<root name>/<relative path>.xmp``), ``original:<key>`` an uploaded original a deleted row
named (``store/projects/<project key>/originals/<xx>/<sha256>``; whether another row still names it
is decided at the file step, under the lock) and ``upload:<key>`` a dataset-import or combine copy
under the project's uploads folder (``source/project_state/<slug>/uploads/...``). A file read in
place from a source folder has no entry: it is never touched.
"""

from __future__ import annotations

import re
from typing import TYPE_CHECKING


if TYPE_CHECKING:
    import uuid
    from collections.abc import Iterable

DERIVED = 'derived'
SIDECAR = 'sidecar'
ORIGINAL = 'original'
UPLOAD = 'upload'
_SOURCE = 'source/'
_SIDECARS = 'sidecars/'
_ORIGINAL_KEY = re.compile(
    r'store/projects/(?P<project>\d+)/originals/[0-9a-f]{2}/(?P<sha>[0-9a-f]{64})'
)


def upload_prefix(project_slug: str) -> str:
    return f'{_SOURCE}project_state/{project_slug}/uploads/'


def original_sha(key: str, project_key: int) -> str | None:
    """The SHA-256 (hex) of an uploaded original of ``project_key``; ``None`` for any other key."""
    match = _ORIGINAL_KEY.fullmatch(key)
    if match is None or int(match['project']) != project_key:
        return None
    return match['sha']


def _owned(key: str, project_key: int, project_slug: str) -> list[str]:
    if original_sha(key, project_key) is not None:
        return [f'{ORIGINAL}:{key}']
    if key.startswith(upload_prefix(project_slug)):
        return [f'{UPLOAD}:{key}']
    return []


def _sidecar(key: str) -> list[str]:
    """A photo under a root has its sidecar at the same relative path; an upload in the store has
    none."""
    if not key.startswith(_SOURCE):
        return []
    return [f'{SIDECAR}:{_SIDECARS}{key.removeprefix(_SOURCE)}.xmp']


def chunk_entries(
    image_ids: Iterable[uuid.UUID],
    photo_keys: Iterable[str],
    file_keys: Iterable[str],
    *,
    project_key: int,
    project_slug: str,
) -> list[str]:
    """The pending entries of a chunk: each photo's derived files, its original or upload copy and
    its sidecar, and each member file's original or upload copy; each entry once, in a stable order."""
    entries = [f'{DERIVED}:{i.hex}' for i in image_ids]
    for key in photo_keys:
        entries += _owned(key, project_key, project_slug) + _sidecar(key)
    for key in file_keys:
        entries += _owned(key, project_key, project_slug)
    return list(dict.fromkeys(entries))
