"""The files of an erased photo: the entries a chunk leaves in ``erasure_jobs.pending_files``.

An entry is ``<kind>:<value>``. ``derived:<image id>`` names the photo's crops and thumbnails,
``sidecar:<path under the derived folder>`` its exported sidecar (``INTERFACE.md`` section 7:
``sidecars/<root name>/<relative path>.xmp``), ``original:<key>`` an uploaded original a deleted row
named (``store/projects/<project key>/originals/<xx>/<sha256>``; whether another row still names it
is decided at the file step, under the lock) and ``upload:<key>`` a dataset-import or combine copy
under the project's uploads folder (``source/project_state/<slug>/uploads/...``).
``face:<image id>/<box id>`` names every cached crop of one erased face of a person (chapter 1
section 7: ``crops/<box id>_<variant>.jpg`` under the photo's image id; the photo stays).
``link:<path under the tree>`` names the hard link of an uploaded original in the readable tree
(``readable/<project slug>/<path>``; it is removed before the original, so no name outlives its photo).
``rawpreview:<sha256>`` names the JPEG kept under the content of an erased camera RAW
(``raw_previews/<sha256[0:2]>/<sha256>.jpg`` under the derived folder).
``quarantine:<sha256>:<key>`` names a folder original (``source/<root>/<path>``) that the library's
``quarantine`` setting moves aside instead of leaving it: the file step moves it into its source's
``.op-quarantine`` folder (``services.library.quarantine``), never deleting it. A file read in place
from a source folder has no other entry: with quarantine off it is never touched.
"""

from __future__ import annotations

import asyncio
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

from src.clients.photo_path import get_photo_path_client
from src.clients.photo_path_errors import PhotoPathError
from src.clients.storage.roots import build_rooted_store
from src.config.storage import storage_root_paths
from src.db.repos import erasure as repo
from src.db.repos.erasure import JobRow
from src.db.repos.photos import lock_original_hashes
from src.db.session import async_session_factory, project_tx
from src.domain.derived_keys import SHA256, box_id, raw_preview_path
from src.domain.raw_formats import is_raw_candidate
from src.domain.sidecar_tags import NotASourceKeyError, sidecar_relative
from src.domain.storage_keys import is_quarantinable, original_sha
from src.services.library import quarantine


if TYPE_CHECKING:
    import uuid
    from collections.abc import Iterable, Sequence

    from src.clients.storage.roots import RootedStore
    from src.db.repos.projects import ProjectRow

DERIVED = 'derived'
SIDECAR = 'sidecar'
ORIGINAL = 'original'
UPLOAD = 'upload'
FACE = 'face'
RAW_PREVIEW = 'rawpreview'
LINK = 'link'
QUARANTINE = 'quarantine'
_SOURCE = 'source/'
SOURCE = _SOURCE
"""The key prefix of a read-only source folder."""


def upload_prefix(project_slug: str) -> str:
    return f'{_SOURCE}project_state/{project_slug}/uploads/'


def _owned(key: str, project_key: int, project_slug: str) -> list[str]:
    if original_sha(key, project_key) is not None:
        return [f'{ORIGINAL}:{key}']
    if key.startswith(upload_prefix(project_slug)):
        return [f'{UPLOAD}:{key}']
    return []


def owned_entries(keys: Iterable[str], project_key: int, project_slug: str) -> list[str]:
    """The ``original:`` and ``upload:`` entries of the files among ``keys`` that the project owns (a
    video's file, for one): each once, in a stable order. A file read in place has none."""
    return list(dict.fromkeys(e for key in keys for e in _owned(key, project_key, project_slug)))


def _sidecar(key: str) -> list[str]:
    """The exported sidecar of a photo under a root (one key rule, :func:`sidecar_relative`); a photo
    that is not under a root has none."""
    try:
        return [f'{SIDECAR}:{sidecar_relative(key)}']
    except NotASourceKeyError:
        return []


def _raw_preview(key: str, sha256: str | None) -> list[str]:
    """The picture kept under the content of a camera RAW that is a photo of its own (the front's
    ``raw_preview``, named by the SHA-256 of the RAW and not by the photo)."""
    return [f'{RAW_PREVIEW}:{sha256}'] if sha256 and is_raw_candidate(key) else []


def _quarantine(key: str, sha256: str | None) -> list[str]:
    """The move of a folder original into quarantine (the content's hash is the proof it moves whole)."""
    return [f'{QUARANTINE}:{sha256}:{key}'] if sha256 and is_quarantinable(key) else []


def chunk_entries(
    image_ids: Iterable[uuid.UUID],
    photo_keys: Iterable[str],
    file_keys: Iterable[str],
    *,
    project_key: int,
    project_slug: str,
    photo_sha256s: Sequence[str | None] = (),
    quarantine: bool = False,
    held_elsewhere: frozenset[str] = frozenset(),
) -> list[str]:
    """The pending entries of a chunk: each photo's derived files, its original or upload copy, its
    sidecar and, for a camera RAW, the picture kept under its content (``photo_sha256s`` holds the
    content hash of each of ``photo_keys``, in the same order), and each member file's original or
    upload copy; each entry once, in a stable order. With ``quarantine`` a photo whose original sits in a
    source folder also gets its ``quarantine:`` entry, unless its key is in ``held_elsewhere``: another
    photo row of the deployment still names that file (a kept combine copy, a second library on the
    same root), so it stays in place."""
    entries = [f'{DERIVED}:{i.hex}' for i in image_ids]
    shas = iter(photo_sha256s)
    for key in photo_keys:
        entries += _owned(key, project_key, project_slug) + _sidecar(key)
        sha = next(shas, None)
        entries += _raw_preview(key, sha)
        if quarantine and key not in held_elsewhere:
            entries += _quarantine(key, sha)
    for key in file_keys:
        entries += _owned(key, project_key, project_slug)
    return list(dict.fromkeys(entries))


def face_entries(faces: Iterable[tuple[uuid.UUID, Sequence[float]]]) -> list[str]:
    """The pending entries of a person's erased faces, given as (image id, normalised box)."""
    return list(dict.fromkeys(f'{FACE}:{image.hex}/{box_id(box)}' for image, box in faces))


GROUP = 512
"""Original entries per locked transaction: the front client's batch (``photo_path.MAX_ITEMS``)."""


@dataclass(frozen=True)
class Pending:
    """A row's pending entries by kind; each kind keeps its entries' text to clear them."""

    derived: dict[str, str] = field(default_factory=dict)
    """entry -> image id"""
    sidecars: dict[str, str] = field(default_factory=dict)
    """entry -> path under the derived folder"""
    originals: dict[str, tuple[str, str]] = field(default_factory=dict)
    """entry -> (key, SHA-256 hex)"""
    uploads: dict[str, str] = field(default_factory=dict)
    """entry -> key"""
    faces: dict[str, tuple[str, str]] = field(default_factory=dict)
    """entry -> (image id, box id)"""
    raw_previews: dict[str, str] = field(default_factory=dict)
    """entry -> path under the derived folder"""
    links: dict[str, str] = field(default_factory=dict)
    """entry -> path under the project's readable tree"""
    quarantines: dict[str, tuple[str, str]] = field(default_factory=dict)
    """entry -> (source key, SHA-256 hex)"""


def _quarantine_entry(value: str) -> tuple[str, str] | None:
    """``(key, sha256)`` of a ``quarantine:<sha256>:<key>`` value, or ``None`` when it is not one."""
    sha, _, key = value.partition(':')
    return (key, sha) if SHA256.fullmatch(sha) and is_quarantinable(key) else None


def split_entries(entries: Iterable[str], project_key: int) -> Pending:
    """Sort the entries by kind; an entry of an unknown kind or a foreign original is refused."""
    pending = Pending()
    for entry in entries:
        kind, _, value = entry.partition(':')
        if kind == DERIVED:
            pending.derived[entry] = value
        elif kind == SIDECAR:
            pending.sidecars[entry] = value
        elif kind == RAW_PREVIEW and SHA256.fullmatch(value):
            pending.raw_previews[entry] = raw_preview_path(value)
        elif kind == LINK and value:
            pending.links[entry] = value
        elif kind == QUARANTINE and (found := _quarantine_entry(value)) is not None:
            pending.quarantines[entry] = found
        elif kind == UPLOAD:
            pending.uploads[entry] = value
        elif kind == FACE and '/' in value:
            image, _, box = value.partition('/')
            pending.faces[entry] = (image, box)
        elif kind == ORIGINAL and (sha := original_sha(value, project_key)) is not None:
            pending.originals[entry] = (value, sha)
        else:
            msg = f'not a pending file entry of project key {project_key}: {entry!r}'
            raise ValueError(msg)
    return pending


async def _clear(project: ProjectRow, row: JobRow, done: Iterable[str], removed: int) -> JobRow:
    async with async_session_factory()() as session, project_tx(session, project.id):
        pending, counts = await repo.clear_pending(session, project.id, row.id, list(done), removed)
    return JobRow(row.id, row.project_id, row.state, counts, pending)


async def _remove_originals(
    project: ProjectRow, row: JobRow, originals: dict[str, tuple[str, str]]
) -> JobRow:
    """Per :data:`GROUP` entries, one short transaction that holds only the advisory locks of the
    hashes (and the job's own row at the clear): lock, count the rows that still name each original,
    send the unnamed ones to the front, clear the group. A recorder of the same bytes takes the lock
    first, so it either recorded its row before (the count sees it) or waits and then finds no
    object and keeps the file again; no row is ever left naming a removed object."""
    client = get_photo_path_client()
    entries = sorted(originals)
    for start in range(0, len(entries), GROUP):
        group = entries[start : start + GROUP]
        hexes = [originals[e][1] for e in group]
        async with async_session_factory()() as session, project_tx(session, project.id):
            await lock_original_hashes(session, project.lock_key, hexes)
            named = await repo.count_rows_naming_original(session, project.id, hexes)
            unnamed = [originals[e][0] for e in group if named.get(originals[e][1], 0) == 0]
            if unnamed:
                await client.forget_originals(project.lock_key, unnamed)
            pending, counts = await repo.clear_pending(
                session, project.id, row.id, group, len(unnamed)
            )
        row = JobRow(row.id, row.project_id, row.state, counts, pending)
    return row


def link_entries(link_paths: Iterable[str]) -> list[str]:
    """The pending entries of the readable-tree links of erased photos (read from the rows before they go)."""
    return list(dict.fromkeys(f'{LINK}:{path}' for path in link_paths))


async def _remove_links(project: ProjectRow, row: JobRow, links: dict[str, str]) -> JobRow:
    """Remove the links, :data:`GROUP` paths per call of the front, then clear them. A link already gone
    counts as done; a link the front could not remove stays pending, so the originals are not removed
    under a name that still shows them (the entries of the originals are cleared by their own step)."""
    client = get_photo_path_client()
    entries = sorted(links)
    for start in range(0, len(entries), GROUP):
        group = entries[start : start + GROUP]
        results = await client.remove_links(
            project.lock_key, project.slug, [links[e] for e in group]
        )
        failed = [e for e, r in zip(group, results, strict=True) if isinstance(r, PhotoPathError)]
        if failed:
            msg = f'{len(failed)} links of an erased photo could not be removed'
            raise RuntimeError(msg)
        row = await _clear(project, row, group, 0)
    return row


async def remove_pending(
    project: ProjectRow, row: JobRow, *, store: RootedStore | None = None
) -> JobRow:
    """Remove the files of the row's pending list, after the rows that named them were committed,
    and clear each kind when it is done; the row after. Repeating it is safe: a file already gone
    counts as done."""
    if not row.pending_files:
        return row
    pending = split_entries(row.pending_files, project.lock_key)
    client = get_photo_path_client()
    if pending.derived:
        await client.forget_derived(project.lock_key, sorted(set(pending.derived.values())))
        row = await _clear(project, row, pending.derived, len(pending.derived))
    if pending.faces:
        boxes: dict[str, list[str]] = {}
        for image, box in sorted(set(pending.faces.values())):
            boxes.setdefault(image, []).append(box)
        await client.forget_derived(project.lock_key, boxes=boxes)
        row = await _clear(project, row, pending.faces, len(pending.faces))
    if pending.sidecars:
        await client.forget_derived(project.lock_key, paths=sorted(set(pending.sidecars.values())))
        row = await _clear(project, row, pending.sidecars, len(pending.sidecars))
    if pending.raw_previews:
        paths = sorted(set(pending.raw_previews.values()))
        await client.forget_derived(project.lock_key, paths=paths)
        row = await _clear(project, row, pending.raw_previews, len(pending.raw_previews))
    if pending.quarantines:
        await quarantine.move_pending(project, pending.quarantines)
        row = await _clear(project, row, pending.quarantines, 0)
    if pending.uploads:
        rooted = store if store is not None else build_rooted_store(storage_root_paths())
        for key in sorted(pending.uploads.values()):
            await asyncio.to_thread(rooted.delete_upload, key, project.slug)
        row = await _clear(project, row, pending.uploads, len(pending.uploads))
    if pending.links:
        row = await _remove_links(project, row, pending.links)
    if pending.originals:
        row = await _remove_originals(project, row, pending.originals)
    return row
