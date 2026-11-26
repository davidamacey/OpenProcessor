"""The other files of a photo's bundle (motion clip, edited copy, recipe, raw file, sidecar), opened.

A file is a ``photo_files`` row. A key under the ``store`` root is named to the front by the route (no
path, no read here); a key under a source folder gets the rooted store's local path, so a key outside
the configured roots is refused and never read. The caller reads the row inside a short session and
sends the file after the session is closed.
"""

from __future__ import annotations

import mimetypes
import posixpath
from dataclasses import dataclass
from typing import TYPE_CHECKING

from src.clients.storage.roots import RootNotConfiguredError, build_rooted_store
from src.config.storage import storage_root_paths
from src.core.exceptions import RequestRejectedError
from src.db.repos import library_photo_reads as reads
from src.domain.storage_keys import STORE_ROOT, parse_key


if TYPE_CHECKING:
    import uuid
    from pathlib import Path

    from sqlalchemy.ext.asyncio import AsyncSession


@dataclass(frozen=True)
class MemberFile:
    """What a route needs to send one member file. ``path`` is set for a file read in place from a
    source folder (the route sends it); a file of the store has none (the route names ``key`` to the
    front, whether the store is a folder or a bucket)."""

    key: str
    display_name: str
    media_type: str
    path: Path | None


def media_type_of(name: str) -> str:
    """The content type of ``name`` by its extension (``mimetypes``), else a plain byte stream."""
    return mimetypes.guess_type(name)[0] or 'application/octet-stream'


async def find_member_file(
    session: AsyncSession, project: uuid.UUID, photo_key: int, role: str, n: int
) -> MemberFile:
    """The ``n``-th file of ``role`` of the photo in storage-key order.

    Raises:
        RequestRejectedError: 404 when the photo has no such file or its key names no reachable root.
    """
    keys = await reads.role_file_keys(session, project, photo_key, role)
    if n >= len(keys):
        raise RequestRejectedError(status_code=404, detail=f'the photo has no {role} file {n}')
    key = keys[n]
    try:
        in_store = parse_key(key).root == STORE_ROOT
        path = None if in_store else build_rooted_store(storage_root_paths()).local_path_for(key)
    except (ValueError, RootNotConfiguredError) as exc:
        raise RequestRejectedError(status_code=404, detail=f'{role} file not reachable') from exc
    name = posixpath.basename(key)
    return MemberFile(key, name, media_type_of(name), path)


def member_present(member: MemberFile) -> bool:
    """Whether the file is there: the store holds the key, or the source folder holds the path.
    Blocking (a bucket asks the network): callers off the loop use a thread."""
    if member.path is not None:
        return member.path.is_file()
    try:
        return build_rooted_store(storage_root_paths()).exists(member.key)
    except RootNotConfiguredError:
        return False
