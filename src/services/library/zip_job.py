"""The job ``library_zip``: write the zip of a selection under the store's ``exports`` kind.

The photos go in capture order, in slices of :data:`~src.domain.export_words.ZIP_PROGRESS_EVERY`, each
slice one pass: the file facts and the served values of the tags are read in short sessions, the copies the
choice and the tags need are made by the Rust front (:meth:`PhotoPathClient.export_copy`, one ExifTool run per copy;
:meth:`PhotoPathClient.sidecar` for the sidecars: ExifTool, never a hand-written file) into the project's exports
folder, a worker thread streams each file into the zip and the copies are removed. The tags and who gets them are
:mod:`src.services.library.zip_tags`. With ``keep`` and nothing to write the entry is the original's own bytes. With
``coarse``, ``drop`` or ``strip`` it is the rewritten copy and the original's bytes are never written to the zip; a
photo whose copy could not be made is left out and named in the manifest, never packed unchanged. A copy that only
adds tags (``keep``, or a burned picture) falls back to the source's own bytes when ExifTool cannot write it, and the
manifest counts it as ``n_tags_not_embedded``.

The zip is written to a ``.part`` file and committed whole (a rename on a folder store, one managed upload
on a bucket). A repeated run starts the zip again from the first photo, so a resumed or re-delivered job
makes the same file. The job is not pausable; a cancel stops between slices and removes the part.

``strip`` asks the front for a copy with every tag removed (colour profile and orientation kept), and writes no tag
and no sidecar. A share's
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
import zipfile
from dataclasses import asdict, dataclass, field, replace
from typing import TYPE_CHECKING, Any, Final

from src.clients.photo_path import ExportCopyItem, SidecarItem, get_photo_path_client
from src.clients.photo_path_errors import PhotoPathError
from src.clients.storage.roots import build_rooted_store
from src.config.storage import storage_root_paths
from src.db.repos import library_zip as repo
from src.db.repos.projects import get_by_id
from src.domain import export_words as words
from src.domain.sidecar_tags import CopyTags, tags_wire
from src.domain.storage_keys import rust_key
from src.domain.wire_ids import to_wire
from src.schemas.curation.library_organise import LibrarySelection
from src.services.curation.location_policy_store import read_location_policy
from src.services.jobs.bound import bound_job_project
from src.services.library import export_tags, zip_export, zip_redaction, zip_tags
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
    from collections.abc import Container, Iterator, Mapping, Sequence

    from src.clients.storage.roots import RootedStore
    from src.tasks.runtime.context import JobContext

_LOG = logging.getLogger(__name__)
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
    untagged: int = 0
    """Entries packed without the tags they were to get (ExifTool could not write them)."""
    no_sidecar: int = 0
    """Entries packed without the sidecar they were to get (ExifTool could not write it, or it could not be read)."""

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


@dataclass
class _Copies:
    """The copies the front made for a slice: each one's store key by photo key, and which of them carry tags."""

    keys: dict[int, str] = field(default_factory=dict)
    tagged: set[int] = field(default_factory=set)


def _copy_item(
    plan: _Plan, work: str, options: zip_tags.Options, tags: CopyTags | None
) -> ExportCopyItem | None:
    """The copy the plan needs, or ``None`` when its entry is the source's own bytes (``keep`` with nothing to
    write, a burned picture with nothing to add)."""
    burned = isinstance(plan.source, zip_redaction.Burned)
    has_tags = tags is not None and bool(tags.tags or tags.position is not None)
    if (options.choice == words.KEEP or burned) and not has_tags:
        return None
    source = (
        plan.source.key if isinstance(plan.source, zip_redaction.Burned) else plan.file.storage_key
    )
    position = (
        None
        if tags is None or tags.position is None
        else {k: v for k, v in asdict(tags.position).items() if v is not None}
    )
    return ExportCopyItem(
        source,
        f'{work}/{plan.photo_key}.copy',
        options.choice,
        allow_list=options.share,
        position=position,
        tags=None if tags is None or not tags.tags else tags_wire(tags.tags),
    )


def _is_picture(plan: _Plan) -> bool:
    """A still of the slice that a copy may be made of: a photo packed by the choice, or a burned picture."""
    return (plan.ordinary and plan.file.media_kind == 'photo') or isinstance(
        plan.source, zip_redaction.Burned
    )


def _entry(plan: _Plan) -> zip_tags.Entry:
    """The tag decision's view of a picture: its original's suffix, and whether it is a burned copy."""
    burned = isinstance(plan.source, zip_redaction.Burned)
    raw = plan.file.source_identifier or plan.file.storage_key
    suffix = '.jpg' if burned else posixpath.splitext(entry_name(raw))[1].lower()
    return zip_tags.Entry(plan.photo_key, suffix, burned)


async def _copies(
    client: Any,
    project_key: int,
    work: str,
    plans: Sequence[_Plan],
    options: zip_tags.Options,
    inside: Mapping[int, CopyTags],
    tally: _Tally,
) -> _Copies:
    """The copy of each photo of the slice that needs one (a place to rewrite, tags to write). A copy that only
    adds tags (``keep`` or a burned picture) that ExifTool cannot write is the source's own bytes, counted in the
    manifest; a copy that rewrites the place is made again without the tags, and a photo whose place could not be
    rewritten is left out and not in the answer, as the share's allow-list copies are."""
    wanted = [(p, _copy_item(p, work, options, inside.get(p.photo_key))) for p in plans]
    asked = [(p, i) for p, i in wanted if i is not None]
    made = _Copies()
    if not asked:
        return made
    retry: list[tuple[_Plan, ExportCopyItem]] = []
    results = await client.export_copy(project_key, [i for _p, i in asked])
    for (plan, item), result in zip(asked, results, strict=True):
        if not isinstance(result, PhotoPathError):
            made.keys[plan.photo_key] = item.destination
            if item.tags:
                made.tagged.add(plan.photo_key)
        elif item.tags:
            tally.untagged += 1
            if plan.ordinary and options.choice != words.KEEP:
                retry.append((plan, replace(item, tags=None, position=None)))
        else:
            _refuse(plan, result, options, tally)
    if retry:
        again = await client.export_copy(project_key, [i for _p, i in retry])
        for (plan, item), result in zip(retry, again, strict=True):
            if isinstance(result, PhotoPathError):
                _refuse(plan, result, options, tally)
            else:
                made.keys[plan.photo_key] = item.destination
    return made


def _refuse(plan: _Plan, result: PhotoPathError, options: zip_tags.Options, tally: _Tally) -> None:
    """A copy that was not made. A photo whose place the choice rewrites is left out, never packed unchanged; a copy
    that only adds tags or a position leaves the entry as the source's own bytes."""
    _LOG.warning('zip copy refused: photo %s, %s: %s', plan.photo_key, result.kind, result.detail)
    if plan.ordinary and options.choice != words.KEEP:
        tally.left_out.append(
            {'image_id': to_wire(plan.file.image_id), 'reason': 'location_not_rewritten'}
        )


async def _sidecars(
    client: Any,
    project_key: int,
    work: str,
    plans: Sequence[_Plan],
    tags: Mapping[int, dict[str, list[str]]],
) -> dict[int, str]:
    """The sidecar of each photo of the slice that has anything to say, kept in the store by the front."""
    planned: list[tuple[_Plan, SidecarItem]] = []
    for plan in plans:
        if plan.photo_key in tags:
            destination = rust_key(f'{work}/{plan.photo_key}.xmp')
            planned.append(
                (
                    plan,
                    SidecarItem(
                        plan.file.storage_key, destination, tags_wire(tags[plan.photo_key])
                    ),
                )
            )
    if not planned:
        return {}
    results = await client.sidecar(project_key, [item for _plan, item in planned])
    return {
        plan.photo_key: f'store/{item.destination}'
        for (plan, item), result in zip(planned, results, strict=True)
        if not isinstance(result, PhotoPathError)
    }


def _source_key(plan: _Plan, copies: _Copies, choice: str) -> str | None:
    """The store key of the bytes of an entry: a burned copy's file (or its tagged copy), the original where nothing
    is rewritten, else the rewritten copy (``None`` when it was not made)."""
    made = copies.keys.get(plan.photo_key)
    if isinstance(plan.source, zip_redaction.Burned):
        return made or plan.source.key
    if plan.source is not None:
        return plan.file.storage_key
    if choice == words.KEEP:
        return made or plan.file.storage_key
    return made


def _write_slice(
    writer: ZipWriter,
    store: RootedStore,
    names: UniqueNames,
    plans: Sequence[_Plan],
    copies: _Copies,
    wanted: Container[int],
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
            'tags': plan.photo_key in copies.tagged,
        }
        if isinstance(plan.source, zip_redaction.Burned):
            entry['redacted'] = True
        if plan.ordinary and plan.photo_key in wanted:
            sidecar_key = sidecars.get(plan.photo_key)
            if sidecar_key is not None:
                entry['sidecar'] = _add_sidecar(writer, store, names, plan.name, sidecar_key)
            if entry['sidecar'] is None:
                tally.no_sidecar += 1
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
        body.update(
            sidecars=bool(params['sidecars']),
            embed_tags=bool(params.get('embed_tags', True)),
            raw_sidecars=bool(params.get('raw_sidecars', True)),
            files=tally.packed,
            left_out=tally.left_out,
        )
        if tally.untagged:
            body['n_tags_not_embedded'] = tally.untagged
        if tally.no_sidecar:
            body['n_sidecars_not_written'] = tally.no_sidecar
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
    options = zip_tags.Options(
        choice,
        share=share,
        embed_tags=bool(ctx.params.get('embed_tags', True)),
        sidecars=bool(ctx.params.get('sidecars', False)),
        raw_sidecars=bool(ctx.params.get('raw_sidecars', True)),
    )
    context = None
    if options.writes_tags:
        async with ctx.session() as session:
            context = await export_tags.read_context(session, project)
    path = await asyncio.to_thread(store.reserve_path, part)
    writer = await asyncio.to_thread(ZipWriter, path)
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
            photos = [p for p in plans if _is_picture(p)]
            slice_tags = (
                await zip_tags.plan_slice(
                    ctx, project, [_entry(p) for p in photos], options, context, str(project)
                )
                if context is not None
                else zip_tags.SliceTags()
            )
            copies = await _copies(
                client, project_key, work_dir, photos, options, slice_tags.inside, tally
            )
            kept = [
                p
                for p in plans
                if not p.ordinary or choice == words.KEEP or p.photo_key in copies.keys
            ]
            side = await _sidecars(
                client, project_key, work_dir, [p for p in kept if p.ordinary], slice_tags.sidecars
            )
            await asyncio.to_thread(
                _write_slice,
                writer,
                store,
                names,
                kept,
                copies,
                slice_tags.sidecars,
                side,
                choice,
                tally,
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
        try:
            await asyncio.to_thread(writer.close)
        except (OSError, ValueError, zipfile.BadZipFile, zipfile.LargeZipFile):
            _LOG.warning('zip_export_writer_close_failed', exc_info=True)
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
