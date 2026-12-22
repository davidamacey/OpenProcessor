"""The files of an erased photo: the entries a chunk leaves in ``erasure_jobs.pending_files``.

An entry is ``<kind>:<value>``. ``derived:<image id>`` names the photo's crops and thumbnails,
``outbound:<image id>`` the burned copies of the photo that left the account (every copy folder under
``exports/outbound/<image id>/``; plan 15 section 4.10),
``sidecar:<path under the derived folder>`` its exported sidecar (``INTERFACE.md`` section 7:
``sidecars/<root name>/<relative path>.xmp``), ``original:<key>`` an uploaded original a deleted row
named (``store/projects/<project key>/originals/<xx>/<sha256>``; whether another row still names it
is decided at the file step, under the lock) and ``upload:<key>`` a dataset-import or combine copy
under the project's uploads folder (``source/project_state/<slug>/uploads/...``).
``face:<image id>/<box id>`` names every cached crop of one erased face of a person (chapter 1
section 7: ``crops/<box id>_<variant>.jpg`` under the photo's image id; the photo stays).
``link:<path under the tree>`` names the hard link of an uploaded original in the readable tree
(``readable/<project slug>/<path>``; it is removed before the original, so no name outlives its photo).
``transcript:<uuid>`` names the file OpenTranscribe holds of an erased video's transcript (its ``speech``
caption row's ``external_ref``; the file step deletes it there last, after every local file, and leaves it pending
while OpenTranscribe is not connected: an entry is never dropped unanswered).
Each call of the front is repeated while the front restarts (``jobs.front_outage``): the call is what is
repeated, so a count is added once.
``rawpreview:<sha256>`` names the JPEG kept under the content of an erased camera RAW
(``raw_previews/<sha256[0:2]>/<sha256>.jpg`` under the derived folder).
``quarantine:<sha256>:<key>`` names a folder original (``source/<root>/<path>``) that the library's
``quarantine`` setting moves aside instead of leaving it: the file step moves it into its source's
``.op-quarantine`` folder (``services.library.quarantine``), never deleting it. A file read in place
from a source folder has no other entry: with quarantine off it is never touched.
``unwalked:<image id>`` is no file: it records an erased photo whose copies in other projects cannot be looked
for (``redrive.py``); it stays on the row and nothing acts on it.
A photo can be added again between a row's commit and its files, also on a first attempt (the copies are
walked in between), so every file step checks what is held now just before it acts (:func:`drop_held_again`).
"""

from __future__ import annotations

import asyncio
import itertools
import logging
import re
import uuid
from dataclasses import dataclass, field
from functools import partial
from typing import TYPE_CHECKING, Any

from src.clients.opentranscribe import TranscribeError
from src.clients.photo_path import get_photo_path_client
from src.clients.photo_path_errors import PhotoPathError
from src.clients.storage.roots import build_rooted_store
from src.config.storage import storage_root_paths
from src.db.repos import (
    erased_originals,
    erasure as repo,
    erasure_kept,
    erasure_redrive as redrive_repo,
)
from src.db.repos.erasure import JobRow
from src.db.repos.photos import lock_original_hashes
from src.db.session import async_session_factory, deployment_tx, project_tx
from src.domain import outbound_keys
from src.domain.derived_keys import SHA256, box_id, raw_preview_path
from src.domain.raw_formats import is_raw_candidate
from src.domain.sidecar_tags import (
    SIDECARS_DIR,
    SOURCE_PREFIX,
    XMP_SUFFIX,
    NotASourceKeyError,
    sidecar_relative,
)
from src.domain.storage_keys import is_quarantinable, original_sha
from src.domain.wire_ids import parse_dashed, to_wire
from src.services.erasure.pending import clear_in
from src.services.erasure.transcripts import TRANSCRIPT, remove_transcripts
from src.services.jobs.front_outage import through_front_outage
from src.services.library import quarantine


if TYPE_CHECKING:
    from collections.abc import Awaitable, Callable, Iterable, Mapping, Sequence

    from sqlalchemy.ext.asyncio import AsyncSession

    from src.clients.photo_path import PhotoPathClient
    from src.clients.storage.roots import RootedStore
    from src.db.repos.projects import ProjectRow

logger = logging.getLogger(__name__)

DERIVED = 'derived'
OUTBOUND = 'outbound'
SIDECAR = 'sidecar'
ORIGINAL = 'original'
UPLOAD = 'upload'
FACE = 'face'
RAW_PREVIEW = 'rawpreview'
LINK = 'link'
QUARANTINE = 'quarantine'
UNWALKED = 'unwalked'
_SOURCE = 'source/'
SOURCE = _SOURCE
"""The key prefix of a read-only source folder."""
_HELD_REASON = 'the erasure file steps keep what the project holds again'
UPLOAD_WRITERS = ('combine', 'dataset_import', 'dataset_upload_extract')
"""The job kinds that put files in a project's uploads folder before any row names them."""


def upload_prefix(project_slug: str) -> str:
    return f'{_SOURCE}project_state/{project_slug}/uploads/'


def _owned(key: str, project_key: int, project_slug: str) -> list[str]:
    if original_sha(key, project_key) is not None:
        return [f'{ORIGINAL}:{key}']
    if key.startswith(upload_prefix(project_slug)):
        return [f'{UPLOAD}:{key}']
    return []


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
    transcripts: Iterable[str] = (),
) -> list[str]:
    """The pending entries of a chunk: each photo's derived files, its original or upload copy, its
    sidecar and, for a camera RAW, the picture kept under its content (``photo_sha256s`` holds the
    content hash of each of ``photo_keys``, in the same order), and each member file's original or
    upload copy; each entry once, in a stable order. With ``quarantine`` a photo whose original sits in a
    source folder also gets its ``quarantine:`` entry, unless its key is in ``held_elsewhere``: another
    photo row of the deployment still names that file (a kept combine copy, a second library on the
    same root), so it stays in place. ``transcripts`` are the OpenTranscribe file ids of the chunk's ``speech``
    rows, read before the rows go; each becomes a ``transcript:`` entry after every local one."""
    wire_ids = [to_wire(i) for i in image_ids]
    entries = [f'{DERIVED}:{i}' for i in wire_ids] + [f'{OUTBOUND}:{i}' for i in wire_ids]
    shas = iter(photo_sha256s)
    for key in photo_keys:
        entries += _owned(key, project_key, project_slug) + _sidecar(key)
        sha = next(shas, None)
        entries += _raw_preview(key, sha)
        if quarantine and key not in held_elsewhere:
            entries += _quarantine(key, sha)
    for key in file_keys:
        entries += _owned(key, project_key, project_slug)
    entries += [f'{TRANSCRIPT}:{file_id}' for file_id in transcripts]
    return list(dict.fromkeys(entries))


def face_entries(faces: Iterable[tuple[uuid.UUID, Sequence[float]]]) -> list[str]:
    """The pending entries of a person's erased faces, given as (image id, normalised box)."""
    return list(dict.fromkeys(f'{FACE}:{to_wire(image)}/{box_id(box)}' for image, box in faces))


GROUP = 512
"""Original entries per locked transaction: the front client's batch (``photo_path.MAX_ITEMS``)."""


@dataclass(frozen=True)
class Pending:
    """A row's pending entries by kind; each kind keeps its entries' text to clear them."""

    derived: dict[str, str] = field(default_factory=dict)
    """entry -> image id"""
    outbound: dict[str, str] = field(default_factory=dict)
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
    transcripts: dict[str, str] = field(default_factory=dict)
    """entry -> OpenTranscribe file id"""


def _quarantine_entry(value: str) -> tuple[str, str] | None:
    """``(key, sha256)`` of a ``quarantine:<sha256>:<key>`` value, or ``None`` when it is not one."""
    sha, _, key = value.partition(':')
    return (key, sha) if SHA256.fullmatch(sha) and is_quarantinable(key) else None


def _is_uuid(value: str) -> bool:
    return parse_dashed(value) is not None


_WIRE_ID = re.compile(r'[0-9a-f]{32}')


def _is_wire_id(value: str) -> bool:
    """A photo's wire id (32 lower-case hex characters): the one shape a store folder may be named by."""
    return _WIRE_ID.fullmatch(value) is not None


def split_entries(entries: Iterable[str], project_key: int) -> Pending:
    """Sort the entries by kind; an entry of an unknown kind or a foreign original is refused."""
    pending = Pending()
    for entry in entries:
        kind, _, value = entry.partition(':')
        if kind == DERIVED:
            pending.derived[entry] = value
        elif kind == OUTBOUND and _is_wire_id(value):
            pending.outbound[entry] = value
        elif kind == SIDECAR:
            pending.sidecars[entry] = value
        elif kind == RAW_PREVIEW and SHA256.fullmatch(value):
            pending.raw_previews[entry] = raw_preview_path(value)
        elif kind == LINK and value:
            pending.links[entry] = value
        elif kind == QUARANTINE and (found := _quarantine_entry(value)) is not None:
            pending.quarantines[entry] = found
        elif kind == TRANSCRIPT and _is_uuid(value):
            pending.transcripts[entry] = value
        elif kind == UPLOAD:
            pending.uploads[entry] = value
        elif kind == FACE and '/' in value:
            image, _, box = value.partition('/')
            pending.faces[entry] = (image, box)
        elif kind == ORIGINAL and (sha := original_sha(value, project_key)) is not None:
            pending.originals[entry] = (value, sha)
        elif kind == UNWALKED:
            continue  # a record, not a file
        else:
            msg = f'not a pending file entry of project key {project_key}: {entry!r}'
            raise ValueError(msg)
    return pending


async def _clear(project: ProjectRow, row: JobRow, done: Iterable[str], removed: int) -> JobRow:
    return await clear_in(project.id, row, done, removed)


def _sidecar_source(path: str) -> str:
    """The key of the photo a ``sidecar:`` entry was made from (the reverse of ``sidecar_relative``)."""
    return SOURCE_PREFIX + path.removeprefix(f'{SIDECARS_DIR}/').removesuffix(XMP_SUFFIX)


def _entry_names(pending: Pending) -> dict[str, tuple[str, str]]:
    """What each entry that names a photo's file stands for, as a ``(kind, value)`` of ``held_again``.
    A sidecar and a RAW preview are made from a photo item, so only a photo keeps them: a member row
    that took the file over (an adopted Live Photo clip) keeps the file alone.
    ``original:`` entries are counted under their own lock at the file step, ``face:`` crops belong to
    photos that stayed, and a ``transcript:`` id is never used twice."""
    images = (*pending.derived.items(), *pending.outbound.items())
    named = {entry: ('image', image) for entry, image in images}
    named |= {entry: ('key', key) for entry, key in pending.uploads.items()}
    named |= {e: ('photo_key', _sidecar_source(path)) for e, path in pending.sidecars.items()}
    named |= {entry: ('link', path) for entry, path in pending.links.items()}
    named |= {
        e: ('photo_sha', path.rsplit('/', 1)[-1].removesuffix('.jpg'))
        for e, path in pending.raw_previews.items()
    }
    return named


async def _held(
    session: AsyncSession, project_id: uuid.UUID, wanted: set[tuple[str, str]]
) -> set[tuple[str, str]]:
    by_kind: dict[str, list[str]] = {'image': [], 'key': [], 'sha': [], 'link': []}
    for kind, value in sorted(wanted):
        by_kind[kind.removeprefix('photo_')].append(value)
    return await redrive_repo.held_again(
        session,
        project_id,
        images=[uuid.UUID(v) for v in by_kind['image']],
        keys=by_kind['key'],
        shas=[bytes.fromhex(v) for v in by_kind['sha']],
        links=by_kind['link'],
    )


async def _moves_held(
    session: AsyncSession,
    project: ProjectRow,
    moves: Mapping[str, tuple[str, str]],
    held: set[tuple[str, str]],
) -> list[str]:
    """The ``quarantine:`` entries not to act on: a file that a photo of any library still names (another
    library can have scanned it since), or that this project holds again. Each stays where it is and its
    tombstone says so."""
    elsewhere = await erasure_kept.source_keys_held(session, [key for key, _ in moves.values()])
    kept = {
        entry: (key, sha)
        for entry, (key, sha) in moves.items()
        if key in elsewhere or ('key', key) in held or ('sha', sha) in held
    }
    await erased_originals.mark_refused(
        session, project.id, [(bytes.fromhex(sha), key) for key, sha in kept.values()]
    )
    return list(kept)


async def drop_held_again(project: ProjectRow, row: JobRow, *, only: str | None = None) -> JobRow:
    """The row without the entries that name something held now, cleared with nothing removed: a person
    can have added the photo anew since the entry was made, and it is not the erased one. ``only`` looks
    at one kind of entry."""
    pending = split_entries(row.pending_files, project.lock_key)
    if only is not None:
        pending = Pending(**{only: getattr(pending, only)})
    named = _entry_names(pending)
    moves = pending.quarantines
    if not named and not moves:
        return row
    wanted = set(named.values())
    wanted |= {('key', key) for key, _ in moves.values()}
    wanted |= {('sha', sha) for _, sha in moves.values()}
    async with async_session_factory()() as session, deployment_tx(session, _HELD_REASON):
        held = await _held(session, project.id, wanted)
        drop = [entry for entry, name in named.items() if name in held]
        drop += await _moves_held(session, project, moves, held)
    return await _clear(project, row, drop, 0) if drop else row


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
        # the whole locked transaction is repeated, so no lock is held while the front is away
        row = await through_front_outage(
            partial(_remove_original_group, client, project, row, originals, group)
        )
    return row


async def _remove_original_group(
    client: PhotoPathClient,
    project: ProjectRow,
    row: JobRow,
    originals: dict[str, tuple[str, str]],
    group: list[str],
) -> JobRow:
    hexes = [originals[e][1] for e in group]
    async with async_session_factory()() as session, project_tx(session, project.id):
        await lock_original_hashes(session, project.lock_key, hexes)
        named = await repo.count_rows_naming_original(session, project.id, hexes)
        unnamed = [originals[e][0] for e in group if named.get(originals[e][1], 0) == 0]
        if unnamed:
            await client.forget_originals(project.lock_key, unnamed)
        pending, counts = await repo.clear_pending(session, project.id, row.id, group, len(unnamed))
    return JobRow(row.id, row.project_id, row.state, counts, pending)


def link_entries(link_paths: Iterable[str]) -> list[str]:
    """The pending entries of the readable-tree links of erased photos (read from the rows before they go)."""
    return list(dict.fromkeys(f'{LINK}:{path}' for path in link_paths))


async def _send_links(project: ProjectRow, links: Mapping[str, str]) -> None:
    """Remove the links, :data:`GROUP` paths per call of the front. A link already gone counts as done; one
    the front could not remove fails the step, so the originals are not removed under a name that still
    shows them."""
    client = get_photo_path_client()
    for batch in itertools.batched(sorted(links), GROUP):
        results = await client.remove_links(
            project.lock_key, project.slug, [links[e] for e in batch]
        )
        failed = sum(isinstance(r, PhotoPathError) for r in results)
        if failed:
            msg = f'{failed} links of an erased photo could not be removed'
            raise RuntimeError(msg)


async def _forget_images(project: ProjectRow, entries: Mapping[str, str]) -> None:
    await get_photo_path_client().forget_derived(project.lock_key, sorted(set(entries.values())))


async def _forget_paths(project: ProjectRow, entries: Mapping[str, str]) -> None:
    await get_photo_path_client().forget_derived(
        project.lock_key, paths=sorted(set(entries.values()))
    )


async def _forget_faces(project: ProjectRow, entries: Mapping[str, tuple[str, str]]) -> None:
    boxes: dict[str, list[str]] = {}
    for image, box in sorted(set(entries.values())):
        boxes.setdefault(image, []).append(box)
    await get_photo_path_client().forget_derived(project.lock_key, boxes=boxes)


async def _delete_outbound(
    store: RootedStore | None, project: ProjectRow, entries: Mapping[str, str]
) -> None:
    rooted = store if store is not None else build_rooted_store(storage_root_paths())
    for image_id in sorted(set(entries.values())):
        await asyncio.to_thread(
            rooted.delete_prefix, outbound_keys.photo_folder(project.lock_key, image_id)
        )


def _unlink_uploads(rooted: RootedStore, keys: Sequence[str], project_slug: str) -> None:
    for key in keys:
        rooted.delete_upload(key, project_slug)


async def _remove_upload_batch(
    project: ProjectRow, row: JobRow, batch: Mapping[str, str], rooted: RootedStore
) -> JobRow | None:
    """One batch of upload-folder files in one short transaction; ``None`` when they have to wait. A
    combine or an import puts a file there before its row commits, and keeps a file already at the path:
    so with the project locked no such job can start, and while one is live the files wait. A path a row
    names again stays."""
    async with async_session_factory()() as session, deployment_tx(session, _HELD_REASON):
        if not await redrive_repo.lock_without_file_writers(session, project.id, UPLOAD_WRITERS):
            return None
        held = await _held(session, project.id, {('key', key) for key in batch.values()})
        keys = sorted({key for key in batch.values() if ('key', key) not in held})
        await asyncio.to_thread(_unlink_uploads, rooted, keys, project.slug)
        pending, counts = await repo.clear_pending(
            session, project.id, row.id, list(batch), len(keys)
        )
    return JobRow(row.id, row.project_id, row.state, counts, pending)


async def _remove_uploads(
    project: ProjectRow, row: JobRow, uploads: Mapping[str, str], store: RootedStore | None
) -> JobRow:
    """The upload-folder files, :data:`GROUP` per transaction: the database drops a session left idle
    in one, so no batch acts on a check it has outlived."""
    rooted = store if store is not None else build_rooted_store(storage_root_paths())
    done = 0
    for batch in itertools.batched(sorted(uploads), GROUP):
        after = await _remove_upload_batch(project, row, {e: uploads[e] for e in batch}, rooted)
        if after is None:
            logger.warning(
                'erasure_uploads_deferred project=%s files=%d', project.slug, len(uploads) - done
            )
            break
        row, done = after, done + len(batch)
    return row


async def _remove_transcripts(project: ProjectRow, row: JobRow) -> JobRow:
    """The file step of the transcripts: only while OpenTranscribe is configured and the sweep found it connected
    (the sweep retries the rest)."""
    from src.services.library.video import transcript_link

    if not await transcript_link.link_usable():
        return row
    try:
        client = await transcript_link.open_client()
    except TranscribeError:
        return row
    try:
        return await remove_transcripts(project.id, row, client)
    finally:
        await client.aclose()


async def _send_left(
    project: ProjectRow,
    row: JobRow,
    kind: str,
    send: Callable[[Mapping[str, Any]], Awaitable[object]],
) -> tuple[JobRow, Mapping[str, Any]]:
    """The call for one kind of entry; what is held now of that kind is dropped just before it, on every
    repeat. The row after and the entries sent."""
    row = await drop_held_again(project, row, only=kind)
    entries = getattr(split_entries(row.pending_files, project.lock_key), kind)
    if entries:
        await send(entries)
    return row, entries


async def _file_step(
    project: ProjectRow,
    row: JobRow,
    kind: str,
    send: Callable[[Mapping[str, Any]], Awaitable[object]],
    *,
    counted: bool = True,
) -> JobRow:
    """Send one kind of entry, repeated while the front restarts, then clear what was sent."""
    if not getattr(split_entries(row.pending_files, project.lock_key), kind):
        return row
    row, done = await through_front_outage(partial(_send_left, project, row, kind, send))
    if not done:
        return row
    return await _clear(project, row, done, len(done) if counted else 0)


async def remove_pending(
    project: ProjectRow,
    row: JobRow,
    *,
    store: RootedStore | None = None,
    with_transcripts: bool = False,
) -> JobRow:
    """Remove the files of the row's pending list, after the rows that named them were committed,
    and clear each kind when it is done; the row after. Repeating it is safe: a file already gone
    counts as done. The OpenTranscribe files go last, after every local one, and only when ``with_transcripts``
    (the end of a job: a chunk loop must not wait for a server that is down once per chunk)."""
    if not row.pending_files:
        return row
    # an unknown entry refuses the whole list before anything goes
    split_entries(row.pending_files, project.lock_key)
    step = partial(_file_step, project)
    row = await step(row, 'derived', partial(_forget_images, project))
    row = await step(row, 'outbound', partial(_delete_outbound, store, project), counted=False)
    row = await step(row, 'faces', partial(_forget_faces, project))
    row = await step(row, 'sidecars', partial(_forget_paths, project))
    row = await step(row, 'raw_previews', partial(_forget_paths, project))
    row = await step(row, 'quarantines', partial(quarantine.move_pending, project), counted=False)
    if uploads := split_entries(row.pending_files, project.lock_key).uploads:
        row = await _remove_uploads(project, row, uploads, store)
    row = await step(row, 'links', partial(_send_links, project), counted=False)
    if originals := split_entries(row.pending_files, project.lock_key).originals:
        row = await _remove_originals(project, row, originals)
    if with_transcripts and split_entries(row.pending_files, project.lock_key).transcripts:
        row = await _remove_transcripts(project, row)
    return row
