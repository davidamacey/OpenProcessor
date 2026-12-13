"""The job ``library_zip``: write the zip of a selection under the store's ``exports`` kind.

The photos go in capture order, in slices of :data:`~src.domain.export_words.ZIP_PROGRESS_EVERY`, each
slice one pass: the file facts and (for sidecars) the served values are read in one short session, the
copies the choice needs are made by the Rust front (:meth:`PhotoPathClient.location_copy` for ``coarse``,
``drop`` and ``strip``, :meth:`PhotoPathClient.sidecar` for the sidecars: ExifTool, never a hand-written file) into
the project's exports folder, a worker thread streams each file into the zip and the copies are removed.
With ``keep`` the entry is the original's own bytes. With ``coarse`` or ``drop`` it is the rewritten copy
and the original's bytes are never written to the zip; a photo whose copy could not be made is left out and
named in the manifest, never packed unchanged.

The zip is written to a ``.part`` file and committed whole (a rename on a folder store, one managed upload
on a bucket). A repeated run starts the zip again from the first photo, so a resumed or re-delivered job
makes the same file. The job is not pausable; a cancel stops between slices and removes the part.

``strip`` asks the front for a copy with every tag removed (colour profile and orientation kept). A share's
zip (``share=True`` of :func:`_write_zip`, chapter 15) never downloads more than the share shows: no sidecar,
entry names ``photo-<n>.<ext>`` unless the choice is ``keep``, a manifest of counts, and its ``coarse`` and
``drop`` copies are allow-list copies (only the served tags and the colour profile and orientation survive).
"""

from __future__ import annotations

import asyncio
import contextlib
import datetime as dt
import itertools
import logging
import posixpath
import re
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Final

from src.clients.photo_path import LocationCopyItem, SidecarItem, get_photo_path_client
from src.clients.photo_path_errors import PhotoPathError
from src.clients.storage.roots import build_rooted_store
from src.config.storage import storage_root_paths
from src.db.repos import (
    library_metadata as metadata_repo,
    library_sidecars as sidecar_repo,
    library_zip as repo,
)
from src.db.repos.projects import get_by_id
from src.domain import export_words as words
from src.domain.sidecar_tags import sidecar_tags, tags_wire
from src.domain.storage_keys import rust_key
from src.domain.wire_ids import to_wire
from src.schemas.curation.library_organise import LibrarySelection
from src.services.curation.location_policy_store import read_location_policy
from src.services.jobs.bound import bound_job_project
from src.services.library import zip_export, zip_redaction
from src.services.library.zip_writer import (
    MANIFEST_NAME,
    UniqueNames,
    ZipWriter,
    entry_name,
    manifest_bytes,
)
from src.tasks.runtime.context import JobResult


if TYPE_CHECKING:
    import uuid
    from collections.abc import Iterator, Mapping, Sequence

    from src.clients.storage.roots import RootedStore
    from src.tasks.runtime.context import JobContext

_LOG = logging.getLogger(__name__)
POLICY_OF_CHOICE: Final = {
    words.KEEP: 'store',
    words.COARSE: 'store_coarse',
    words.DROP: 'drop',
    words.STRIP: 'drop',
}
"""The location policy a sidecar is written under for each choice (``src/domain/sidecar_tags.py``)."""
_READ_ERRORS: Final = (OSError, ValueError)
_EXTENSION: Final = re.compile(r'\.[a-z0-9]{1,8}')


class ZipRefusedError(RuntimeError):
    """The job may not run as asked (the policy no longer allows the choice, or the selection grew past the
    limits): nothing is written."""


@dataclass
class _Tally:
    packed: list[dict[str, Any]] = field(default_factory=list)
    packed_keys: list[int] = field(default_factory=list)
    left_out: list[dict[str, str]] = field(default_factory=list)

    @property
    def video_pending(self) -> int:
        """Videos left out because their covered copy was not ready when the job began."""
        return sum(1 for e in self.left_out if e['reason'] == zip_redaction.VIDEO_PENDING)


@dataclass(frozen=True)
class _Plan:
    photo_key: int
    file: repo.PhotoFile
    name: str
    source: zip_redaction.Burned | zip_redaction.OwnVideo | None = None
    """What replaces the usual photo path: a burned copy's file, a video's own file; ``None`` for a photo as it always was."""

    @property
    def ordinary(self) -> bool:
        """A photo packed by the location choice (copy, sidecar), not a burned file or a video."""
        return self.source is None


def _numbered_name(number: int, raw: str, kind: str = 'photo', extension: str | None = None) -> str:
    """``<kind>-<number>`` and the extension of ``raw`` (or ``extension``) when it is a plain one: a share's
    entry never carries the owner's file name."""
    ext = extension or posixpath.splitext(entry_name(raw))[1].lower()
    return f'{kind}-{number}{ext if _EXTENSION.fullmatch(ext) else ""}'


def _plan_slice(
    slice_keys: Sequence[int],
    files: dict[int, repo.PhotoFile],
    names: UniqueNames,
    numbers: Iterator[int] | None = None,
    sources: Mapping[int, zip_redaction.Source] | None = None,
    tally: _Tally | None = None,
) -> list[_Plan]:
    """The entry of each item of the slice: the owner's file name made safe by ``entry_name`` (the one
    base-name rule), or with ``numbers`` a share's ``<kind>-<n>.<ext>``. A burned copy's entry carries the
    extension of its file; an item the job could not take now is left out and counted in ``tally``."""
    plans: list[_Plan] = []
    for key in slice_keys:
        found = files.get(key)
        if found is None:
            continue
        source = (sources or {}).get(key)
        if source is None and found.media_kind != 'photo':
            source = zip_redaction.LeftOut(
                zip_redaction.VIDEO_PENDING
            )  # a video is never packed unchecked
        if isinstance(source, zip_redaction.LeftOut):
            if tally is not None:
                tally.left_out.append(
                    {'image_id': to_wire(found.image_id), 'reason': source.reason}
                )
            continue
        raw = found.source_identifier or found.storage_key
        extension = (
            None
            if source is None or isinstance(source, zip_redaction.OwnVideo)
            else source.extension
        )
        if extension is not None:
            raw = posixpath.splitext(entry_name(raw))[0] + extension
        kind = 'video' if found.media_kind == 'video' else 'photo'
        name = raw if numbers is None else _numbered_name(next(numbers), raw, kind, extension)
        plans.append(_Plan(key, found, names.take(name), source))
    return plans


async def _copies(
    client: Any,
    project_key: int,
    work: str,
    plans: Sequence[_Plan],
    choice: str,
    tally: _Tally,
    *,
    share: bool,
) -> dict[int, str]:
    """The rewritten copy of each photo of the slice by photo key (none for ``keep``); a photo whose copy
    was not made is left out and not in the answer. A share's copies are allow-list copies."""
    if choice == words.KEEP:
        return {}
    items = [
        LocationCopyItem(p.file.storage_key, f'{work}/{p.photo_key}.copy', choice, allow_list=share)
        for p in plans
    ]
    results = await client.location_copy(project_key, items)
    made: dict[int, str] = {}
    for plan, item, result in zip(plans, items, results, strict=True):
        if isinstance(result, PhotoPathError):
            _LOG.warning(
                'zip copy refused: photo %s, %s: %s', plan.photo_key, result.kind, result.detail
            )
            tally.left_out.append(
                {'image_id': to_wire(plan.file.image_id), 'reason': 'location_not_rewritten'}
            )
        else:
            made[plan.photo_key] = item.destination
    return made


async def _sidecars(
    ctx: JobContext,
    client: Any,
    project: uuid.UUID,
    origin: str,
    project_key: int,
    work: str,
    plans: Sequence[_Plan],
    choice: str,
) -> dict[int, str]:
    """The sidecar of each photo of the slice that has anything to say, kept in the store by the front."""
    async with ctx.session() as session:
        rows = {
            r.photo_key: r
            for r in await sidecar_repo.sidecar_rows(session, [p.photo_key for p in plans])
        }
        paths = await metadata_repo.keyword_paths(session, project, list(rows))
    planned: list[tuple[_Plan, SidecarItem]] = []
    for plan in plans:
        row = rows.get(plan.photo_key)
        if row is None:
            continue
        tags = sidecar_tags(
            taken_local=row.taken_local,
            taken_utc=row.taken_utc,
            lat=row.lat,
            lon=row.lon,
            altitude_m=row.altitude_m,
            title=row.title,
            caption=row.caption,
            keyword_paths=paths.get(plan.photo_key, ()),
            location_policy=POLICY_OF_CHOICE[choice],
            origin=origin,
        )
        if tags:
            destination = rust_key(f'{work}/{plan.photo_key}.xmp')
            planned.append((plan, SidecarItem(plan.file.storage_key, destination, tags_wire(tags))))
    if not planned:
        return {}
    results = await client.sidecar(project_key, [item for _plan, item in planned])
    return {
        plan.photo_key: f'store/{item.destination}'
        for (plan, item), result in zip(planned, results, strict=True)
        if not isinstance(result, PhotoPathError)
    }


def _source_key(plan: _Plan, copies: dict[int, str], choice: str) -> str | None:
    """The store key of the bytes of an entry: a burned copy's file, the original where nothing is rewritten, else
    the rewritten copy (``None`` when it was not made)."""
    if isinstance(plan.source, zip_redaction.Burned):
        return plan.source.key
    if plan.source is not None or choice == words.KEEP:
        return plan.file.storage_key
    return copies.get(plan.photo_key)


def _write_slice(
    writer: ZipWriter,
    store: RootedStore,
    names: UniqueNames,
    plans: Sequence[_Plan],
    copies: dict[int, str],
    sidecars: dict[int, str],
    choice: str,
    tally: _Tally,
) -> None:
    """Stream each file of the slice into the zip (a worker thread: files and a bucket block)."""
    for plan in plans:
        source_key = _source_key(plan, copies, choice)
        if source_key is None:
            continue
        try:
            with store.open_read(source_key) as source:
                written = writer.add_stream(plan.name, source, _size_of(store, source_key, plan))
        except _READ_ERRORS:
            tally.left_out.append(
                {'image_id': to_wire(plan.file.image_id), 'reason': 'original_unreadable'}
            )
            continue
        entry: dict[str, Any] = {
            'name': plan.name,
            'image_id': to_wire(plan.file.image_id),
            'size_bytes': written,
            'sidecar': None,
        }
        if isinstance(plan.source, zip_redaction.Burned):
            entry['redacted'] = True
        sidecar_key = sidecars.get(plan.photo_key)
        if sidecar_key is not None:
            entry['sidecar'] = _add_sidecar(writer, store, names, plan.name, sidecar_key)
        tally.packed.append(entry)
        tally.packed_keys.append(plan.photo_key)


def _size_of(store: RootedStore, key: str, plan: _Plan) -> int:
    """The bytes an entry is expected to hold: the stored file's own size, except that an original is as the row says."""
    return plan.file.size_bytes if key == plan.file.storage_key else store.stat(key).size


def _add_sidecar(
    writer: ZipWriter, store: RootedStore, names: UniqueNames, entry: str, key: str
) -> str | None:
    name = names.take_exact(f'{entry}.xmp')
    try:
        with store.open_read(key) as source:
            writer.add_stream(name, source, store.stat(key).size)
    except _READ_ERRORS:
        return None
    return name


async def _ordered(ctx: JobContext, project: uuid.UUID) -> list[repo.OrderedPhoto]:
    """The photos of the selection in capture order, held to the limits again (it may have changed)."""
    parts = [LibrarySelection.model_validate(p) for p in ctx.params['parts']]
    async with ctx.session() as session:
        measured = await zip_export.measure(
            session, project, parts, watermark=ctx.params.get('max_key')
        )
        if measured.refusal is not None:
            raise ZipRefusedError(measured.refusal)
        return await repo.capture_order(session, project, measured.keys)


def _manifest(params: Any, tally: _Tally, now: dt.datetime, *, share: bool) -> bytes:
    body: dict[str, Any] = {
        'made_at': now.isoformat().replace('+00:00', 'Z'),
        'location': params['location'],
        'n_files': len(tally.packed),
    }
    if share:
        body['n_left_out'] = len(tally.left_out)
    else:
        body.update(sidecars=bool(params['sidecars']), files=tally.packed, left_out=tally.left_out)
    if tally.video_pending:
        body[zip_redaction.VIDEO_PENDING] = tally.video_pending
    return manifest_bytes(body)


async def _discard(store: RootedStore, *keys: str) -> None:
    for key in keys:
        with contextlib.suppress(OSError):
            await asyncio.to_thread(store.delete_prefix, key)


async def run_zip_job(ctx: JobContext) -> JobResult:
    """``library_zip``: the zip of the job's selection, or ``{'cancelled': True}``."""
    choice = str(ctx.params['location'])
    async with bound_job_project(ctx) as project:
        policy, _revision = await read_location_policy(fresh=True)
        if choice not in words.allowed_values(policy):
            raise ZipRefusedError(words.NOT_ALLOWED_BY_POLICY)
        order = await _ordered(ctx, project)
        async with ctx.session() as session:
            record = await get_by_id(session, project)
        if record is None:
            raise LookupError(f'project {project} is gone')
        return await _write_zip(ctx, project, record.lock_key, order, choice)


async def _write_zip(
    ctx: JobContext,
    project: uuid.UUID,
    project_key: int,
    order: Sequence[repo.OrderedPhoto],
    choice: str,
    *,
    share: bool = False,
) -> JobResult:
    """Write the zip of ``order`` under ``choice``. ``share`` is the zip of a shared link (chapter 15): it
    never downloads more than the share shows, so it has no sidecar, numbers its entries unless the choice
    is ``keep``, asks for allow-list copies and writes a manifest of counts only."""
    store = build_rooted_store(storage_root_paths())
    client = get_photo_path_client()
    part, final = (
        zip_export.part_key(project_key, ctx.job_id),
        zip_export.zip_key(project_key, ctx.job_id),
    )
    work_dir = zip_export.work_prefix(project_key, ctx.job_id)
    names, tally = UniqueNames([MANIFEST_NAME]), _Tally()
    path = await asyncio.to_thread(store.reserve_path, part)
    writer = await asyncio.to_thread(ZipWriter, path)
    sidecars = bool(ctx.params.get('sidecars', False)) and not share
    numbers = itertools.count(1) if share and choice != words.KEEP else None
    done = 0
    try:
        for start in range(0, len(order), words.ZIP_PROGRESS_EVERY):
            if ctx.cancelled():
                await asyncio.to_thread(writer.close)
                await _discard(store, part, work_dir)
                return JobResult({'cancelled': True, 'n_photos': len(tally.packed)})
            keys = [o.photo_key for o in order[start : start + words.ZIP_PROGRESS_EVERY]]
            async with ctx.session() as session:
                files = await repo.photo_files(session, project, keys)
            sources = await zip_redaction.slice_sources(
                ctx,
                project,
                project_key,
                files,
                'share_file' if share else 'export',
                original_video=choice == words.KEEP,
            )
            plans = _plan_slice(keys, files, names, numbers, sources, tally)
            ordinary = [p for p in plans if p.ordinary and p.file.media_kind == 'photo']
            copies = await _copies(
                client, project_key, work_dir, ordinary, choice, tally, share=share
            )
            kept = [
                p for p in plans if not p.ordinary or choice == words.KEEP or p.photo_key in copies
            ]
            side = (
                await _sidecars(
                    ctx,
                    client,
                    project,
                    str(project),
                    project_key,
                    work_dir,
                    [p for p in kept if p in ordinary],
                    choice,
                )
                if sidecars
                else {}
            )
            await asyncio.to_thread(
                _write_slice, writer, store, names, kept, copies, side, choice, tally
            )
            await _discard(store, work_dir)
            done += len(keys)
            await ctx.progress(
                done, len(order), 'writing', {'left_out': len(tally.left_out)}, force=True
            )
        now = dt.datetime.now(dt.UTC)
        await asyncio.to_thread(
            writer.add_bytes, MANIFEST_NAME, _manifest(ctx.params, tally, now, share=share)
        )
        await asyncio.to_thread(writer.close)
        size = path.stat().st_size
        await asyncio.to_thread(store.commit, part, final)
    except BaseException:
        with contextlib.suppress(Exception):
            await asyncio.to_thread(writer.close)
        await _discard(store, part, work_dir)
        raise
    result = zip_export.result_of(
        final,
        size,
        len(tally.packed),
        len(tally.left_out),
        photo_keys=tally.packed_keys if share else None,
        video_pending=tally.video_pending,
    )
    return JobResult(result, with_errors=bool(tally.left_out))
