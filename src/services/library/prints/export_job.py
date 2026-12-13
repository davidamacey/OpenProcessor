"""The body of job kind ``library_print_export``: one file from a print document, stored under the exports kind.

The document and its output row are read by key. The job then

1. refuses a document that changed since the person pressed Export, or that holds a photo that can no longer
   be printed (``stale.py``): nothing is cut for it;
2. has the engine cut each slot's crop once at its ladder size, or for prints at the exact pixels of the
   size at 300 ppi (``cut_files``: one engine call per photo,
   twenty photos at a time so progress and cancel have a grain) and places the files in the program's input
   folder under a name of the layout's own making (``render_document.slot_file``). Where the library's export
   styles cover a face or a plate of a slot's photo, the box is drawn on that slot's crop file before the program
   reads it (``_burn_inputs``; a photo not yet analyzed stops the export: fail closed);
3. writes the file: for books, calendars, collages and contact sheets the PDF (``print_engine.render_pdf``
   with the job's remaining time and its cancel), for prints the tagged JPEGs (``tag_jpegs``) packed by the zip
   writer with stored entries named ``<file stem>_<size>.jpg`` and a manifest;
4. stores it atomically (a part file and a commit, as the zip job does), records the output ``done`` with its
   report (counts, levels, page and slot ids only: no file name and no caption, so an erased photo leaves
   nothing behind) and queues the sweep.

Every end that is not ``done`` marks the output ``failed`` and removes the part file. Whatever the end, the
crops this job cut (the files that were missing when it asked) are forgotten again: only a print
export asks a ladder or print size and one runs at a time per library, so no other writer wants them
(``INTERFACE.md`` fact 4). Python opens no photo but to draw a cover on a crop (``redaction_render``): the engine
cuts, the program embeds.
"""

from __future__ import annotations

import asyncio
import contextlib
import datetime as dt
import json
import posixpath
import time
import uuid
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from functools import partial
from typing import TYPE_CHECKING, Any, Final

from src.clients import print_engine
from src.clients.photo_path import get_photo_path_client
from src.clients.photo_path_errors import PhotoPathUnavailableError
from src.clients.storage.roots import build_rooted_store
from src.clients.storage.scratch import place_all, rewrite_each
from src.config.job_kinds.library_print_export import EXPORT_SOFT_LIMIT_S
from src.config.project_context import current_project_key
from src.config.storage import storage_root_paths, store_is_bucket
from src.core.logging import get_logger
from src.db.repos import print_documents, print_outputs
from src.db.repos.photos import PhotoRow, load_photos, photo_names
from src.db.session import async_session_factory
from src.domain.job_failure import JobFailedError
from src.domain.print_geometry import load_catalogue
from src.domain.print_words import EXPORT_FAILURE_WORDS
from src.domain.redaction import Covered, in_crop
from src.domain.storage_keys import store_kind_key
from src.services.curation.derived_files import DerivedBusyError, DerivedRenderError
from src.services.curation.image_facts import stored_file_name
from src.services.jobs.bound import bound_job_project
from src.services.library.job_scratch import STORE_ERRORS, scratch_folder
from src.services.library.memories.eligibility import EligibilityError, eligibility
from src.services.library.prints import caption_contrast, render_document, stale, sweep
from src.services.library.prints.export_report import report_of
from src.services.library.render.crops import CropFetch, CutWant, NewCut, cut_files
from src.services.library.render.render_job import derived_of_row
from src.services.library.zip_writer import MANIFEST_NAME, UniqueNames, ZipWriter, manifest_bytes
from src.services.privacy import outbound
from src.services.privacy.redact_boxes import redact_for_photos
from src.services.privacy.redaction_render import FrameUnreadableError, burn_crop


if TYPE_CHECKING:
    from collections.abc import AsyncIterator, Sequence
    from pathlib import Path

    from src.clients.storage.roots import RootedStore
    from src.tasks.runtime.context import JobContext

logger = get_logger(__name__)

KIND: Final = 'library_print_export'
EXPORT_DIR: Final = 'prints'
"""The folder of the outputs below the project's exports folder."""
PROGRESS_EVERY: Final = 20
"""Photos cut between two progress writes and two looks at the cancel."""
LIMIT_MARGIN_S: Final = 120
_NAMESPACE: Final = uuid.UUID('6f1a2d9e-3c1b-4c55-9d2a-0b7e41a5c1d3')
"""The namespace the PDF ``DocumentID`` is derived in from the document's public id (UUIDv5, RFC 9562)."""
_SIZE_TOLERANCE_MM: Final = 0.05


@dataclass(frozen=True)
class OutputKeys:
    """Where an output's file lives in the store while it is written and when it is whole."""

    part: str
    final: str


def output_keys(project_key: int, output_id: str, media: str) -> OutputKeys:
    """``store/projects/<key>/derived/exports/prints/<output id>.pdf`` (or ``.zip``), and its part file."""
    final = store_kind_key(str(project_key), 'exports', EXPORT_DIR, f'{output_id}.{media}')
    return OutputKeys(f'{final}.part', final)


def document_id(print_id: str) -> str:
    """The hyphenated UUID the PDF names its document by: the same for every export of one print document, so
    a re-export after an edit keeps its ``DocumentID`` while the ``InstanceID`` changes."""
    return str(uuid.uuid5(_NAMESPACE, print_id))


def _failure(code: str) -> JobFailedError:
    return JobFailedError(code, EXPORT_FAILURE_WORDS[code])


@dataclass
class _Run:
    """What one export knows while it runs."""

    ctx: JobContext
    project: uuid.UUID
    store: RootedStore
    doc: print_documents.DocumentRow
    output: print_outputs.OutputRow
    keys: OutputKeys
    started: float = field(default_factory=time.monotonic)
    new_cuts: list[NewCut] = field(default_factory=list)
    covered: dict[int, list[Covered]] = field(default_factory=dict)
    """The boxes to blur or cover on each photo of the layout, by photo key: what the library's export styles say."""

    def remaining_s(self) -> float:
        return max(1.0, EXPORT_SOFT_LIMIT_S - LIMIT_MARGIN_S - (time.monotonic() - self.started))


async def run(ctx: JobContext) -> dict[str, Any]:
    """Make the file of the print document named by ``params['print_id']``, for the output of this job."""
    print_id = uuid.UUID(str(ctx.params['print_id']))
    async with bound_job_project(ctx) as project:
        async with ctx.session() as session:
            doc = await print_documents.load_document(session, project, print_id)
            output = (
                None
                if doc is None
                else await print_outputs.newest_output(session, project, doc.print_key)
            )
        if doc is None or output is None or output.job_id != ctx.job_id:
            return {'skipped': 'the print or its export is gone'}
        if output.status not in ('queued', 'running'):
            return {'skipped': f'the export is {output.status}'}
        store = build_rooted_store(storage_root_paths())
        keys = output_keys(current_project_key(), output.output_id, output.media)
        state = _Run(ctx, project, store, doc, output, keys)
        try:
            result = await _export(state)
        except BaseException as exc:
            await _undo(state, getattr(exc, 'code', 'export_failed'))
            raise
        else:
            if result.get('cancelled'):
                await _undo(state, 'cancelled')
            return result
        finally:
            await _forget(state)


async def _export(run: _Run) -> dict[str, Any]:
    ctx, doc = run.ctx, run.doc
    async with ctx.session() as session:
        if not await print_outputs.mark_output_running(session, run.output.output_key):
            return {'skipped': 'the export ended or was deleted'}
    if doc.state != 'draft' or doc.revision != run.output.layout_revision:
        raise _failure('print_changed')
    try:
        needs = render_document.slot_needs(doc.layout, exact=doc.kind == 'prints')
    except render_document.LayoutShapeError as exc:
        logger.warning('print_layout_unreadable', job_id=str(ctx.job_id), error=str(exc))
        raise _failure('print_layout_unreadable') from None
    rows = await _photos(run, needs)
    run.covered = await _covered_boxes(run, sorted(rows))
    sizes = {key: (row.width, row.height) for key, row in rows.items()}
    async with scratch_folder('print') as folder:
        inputs = folder / 'in'
        await asyncio.to_thread(inputs.mkdir)
        if not await _cut(run, needs, rows, sizes, inputs, folder):
            return {'cancelled': True}
        await ctx.progress(len(rows), len(rows), 'writing', force=True)
        path = await asyncio.to_thread(run.store.reserve_path, run.keys.part)
        if run.output.media == 'zip':
            extra = await _zip(run, needs, rows, inputs, folder, path)
        else:
            extra = await _pdf(run, sizes, inputs, folder, path)
        if extra is None:
            return {'cancelled': True}
    return await _store(run, needs, sizes, path, extra)


async def _photos(run: _Run, needs: Sequence[render_document.SlotNeed]) -> dict[int, PhotoRow]:
    """The rows of the photos the layout shows, after the rules were read again: a document with a photo
    that can no longer be printed is refused, never printed without it."""
    try:
        async with async_session_factory()() as plain:
            rules = await eligibility(plain, run.project)
    except EligibilityError:
        raise _failure('print_stale_slots') from None
    keys = sorted({n.photo_key for n in needs})
    async with run.ctx.session() as session:
        gone = await stale.stale_print_keys(
            session, run.project, rules, [stale.Held(run.doc.print_key, run.doc.n_photos)]
        )
        if gone:
            raise _failure('print_stale_slots')
        rows = {r.photo_key: r for r in await load_photos(session, run.project, keys)}
    if len(rows) != len(keys):
        raise _failure('photo_unreadable')
    return rows


async def _cut(
    run: _Run,
    needs: Sequence[render_document.SlotNeed],
    rows: dict[int, PhotoRow],
    sizes: dict[int, tuple[int, int]],
    inputs: Path,
    folder: Path,
) -> bool:
    """Cut every slot's crop and place it in ``inputs``; ``False`` when the job was cancelled."""
    order = list(rows)
    async with _fetching(run.store, folder) as fetch:
        for start in range(0, len(order), PROGRESS_EVERY):
            if run.ctx.cancelled():
                return False
            chunk = set(order[start : start + PROGRESS_EVERY])
            mine = [n for n in needs if n.photo_key in chunk]
            wants = [
                CutWant(
                    derived_of_row(rows[n.photo_key], run.store),
                    n.crop,
                    render_document.asked_px(n, sizes[n.photo_key]),
                )
                for n in mine
            ]
            try:
                made = await cut_files(wants, fetch, track_new=True)
            except DerivedBusyError:
                raise _failure('engine_busy') from None
            except (DerivedRenderError, FileNotFoundError):
                raise _failure('photo_unreadable') from None
            except STORE_ERRORS:
                raise _failure('store_unavailable') from None
            run.new_cuts.extend(made.new)
            await asyncio.to_thread(place_all, made.files, [inputs / n.file for n in mine])
            await _burn_inputs(run, mine, inputs)
            await run.ctx.progress(start + len(chunk), len(order), 'cutting', force=True)
    return True


async def _covered_boxes(run: _Run, keys: Sequence[int]) -> dict[int, list[Covered]]:
    """The boxes the library's export styles cover on the photos of the layout (plan 15 section 4.12: the print export
    takes photos only, burned when a redaction applies). A photo whose analysis is not settled stops the export: it
    would otherwise print a face or a plate it has not looked for yet."""
    async with run.ctx.session() as session:
        wanted, _revision = await outbound.send_styles(session, run.project, 'export')
        if wanted.is_show:
            return {}
        found = await redact_for_photos(session, run.project, keys, wanted.by_kind())
    if any(r.pending for r in found.values()):
        raise _failure('redaction_pending')
    return {key: outbound.covered(r.boxes) for key, r in found.items() if r.boxes}


async def _burn_inputs(run: _Run, needs: Sequence[render_document.SlotNeed], inputs: Path) -> None:
    """Draw the boxes of each slot's photo on its crop file in the program's input folder. The file is a link to the
    cut the engine keeps: it is replaced by a new file, never written through."""
    if not run.covered:
        return
    burned = [(n, run.covered[n.photo_key]) for n in needs if n.photo_key in run.covered]
    try:
        await asyncio.to_thread(_burn_files, burned, inputs)
    except FrameUnreadableError:
        raise _failure('redaction_unreadable') from None


def _burn_files(
    burned: Sequence[tuple[render_document.SlotNeed, list[Covered]]], inputs: Path
) -> None:
    rewrite_each(
        [
            (inputs / need.file, partial(burn_crop, boxes=in_crop(boxes, need.crop)))
            for need, boxes in burned
        ]
    )


@asynccontextmanager
async def _fetching(store: RootedStore, folder: Path) -> AsyncIterator[CropFetch | None]:
    """With a bucket store, the folder the crop files are fetched into (inside the job's scratch folder)."""
    if not store_is_bucket():
        yield None
        return
    fetched = folder / 'fetched'
    await asyncio.to_thread(fetched.mkdir)
    yield CropFetch(store, fetched)


def _engine_failure(exc: print_engine.PrintEngineError, job_id: uuid.UUID) -> JobFailedError:
    logger.warning(
        'print_program_failed',
        job_id=str(job_id),
        code=exc.code,
        message=exc.log_message,
        page=exc.page,
        item=exc.item,
        stderr=exc.stderr_tail[-500:],
    )
    return JobFailedError(exc.code, exc.sentence)


def _ground_of(run: _Run, request: Path, inputs: Path) -> caption_contrast.Ground:
    """What the caption correction asks the ground under the captions with: the print program, under the job's
    remaining time and its cancel."""

    def ground(asks: Sequence[print_engine.GroundAsk]) -> list[list[float]]:
        return print_engine.ground_cells(
            request, asks, inputs, timeout_s=run.remaining_s(), cancelled=run.ctx.cancelled
        )

    return ground


async def _pdf(
    run: _Run,
    sizes: dict[int, tuple[int, int]],
    inputs: Path,
    folder: Path,
    path: Path,
) -> dict[str, Any] | None:
    """Write the PDF into ``path``; the program's report as ``extra``, ``None`` when cancelled."""
    profile = load_catalogue().profile(run.doc.profile_id)
    document = render_document.render_document(
        run.doc.layout,
        title=run.doc.title,
        standard=profile.standard,
        document_id=document_id(run.doc.print_id),
        created=dt.datetime.now(dt.UTC),
        sizes=sizes,
    )
    listing = folder / 'document.json'
    try:
        await asyncio.to_thread(
            caption_contrast.apply, document, _ground_of(run, folder / 'ground.json', inputs)
        )
        await asyncio.to_thread(listing.write_text, json.dumps(document), 'utf-8')
        report = await asyncio.to_thread(
            print_engine.render_pdf,
            listing,
            inputs,
            path,
            timeout_s=run.remaining_s(),
            cancelled=run.ctx.cancelled,
        )
    except print_engine.PrintEngineError as exc:
        if exc.code == 'cancelled':
            return None
        raise _engine_failure(exc, run.ctx.job_id) from None
    return {'program': report, 'pages': report.pages}


def _size_id(page: dict[str, Any]) -> str:
    """The print size a page of a ``prints`` document is: the catalogue's size of that paper, else its
    dimensions."""
    width, height = sorted(float(v) for v in page['trim_mm'])
    for size in load_catalogue().print_sizes:
        short, long = sorted((size.width_mm, size.height_mm))
        if abs(short - width) <= _SIZE_TOLERANCE_MM and abs(long - height) <= _SIZE_TOLERANCE_MM:
            return size.print_size_id
    return f'{width:g}x{height:g}mm'


async def _zip(
    run: _Run,
    needs: Sequence[render_document.SlotNeed],
    rows: dict[int, PhotoRow],
    inputs: Path,
    folder: Path,
    path: Path,
) -> dict[str, Any] | None:
    """Tag each print JPEG and pack them into the zip at ``path``; ``None`` when cancelled."""
    tagged = folder / 'tagged'
    await asyncio.to_thread(tagged.mkdir)
    listing = folder / 'list.json'
    await asyncio.to_thread(print_engine.write_tag_list, listing, [n.file for n in needs])
    try:
        await asyncio.to_thread(
            print_engine.tag_jpegs,
            listing,
            inputs,
            tagged,
            timeout_s=run.remaining_s(),
            cancelled=run.ctx.cancelled,
        )
    except print_engine.PrintEngineError as exc:
        if exc.code == 'cancelled':
            return None
        raise _engine_failure(exc, run.ctx.job_id) from None
    async with run.ctx.session() as session:
        named = await photo_names(session, run.project, list(rows))
    pages = run.doc.layout['pages']
    entries = [
        (
            n,
            posixpath.splitext(stored_file_name(*named[n.photo_key]))[0],
            _size_id(pages[n.page - 1]),
        )
        for n in needs
    ]
    packed = await asyncio.to_thread(_pack, path, tagged, entries, rows, run.doc.title)
    return {'pages': len(pages), 'packed': packed}


def _pack(
    path: Path,
    tagged: Path,
    entries: Sequence[tuple[render_document.SlotNeed, str, str]],
    rows: dict[int, PhotoRow],
    title: str,
) -> int:
    names = UniqueNames([MANIFEST_NAME])
    manifest: list[dict[str, Any]] = []
    writer = ZipWriter(path)
    try:
        for need, stem, size_id in entries:
            name = names.take(f'{stem}_{size_id}.jpg')
            source = tagged / need.file
            with source.open('rb') as handle:
                writer.add_stream(name, handle, source.stat().st_size)
            manifest.append(
                {'name': name, 'image_id': rows[need.photo_key].image_id, 'size': size_id}
            )
        made = dt.datetime.now(dt.UTC).isoformat().replace('+00:00', 'Z')
        writer.add_bytes(
            MANIFEST_NAME,
            manifest_bytes(
                {'made_at': made, 'title': title, 'n_files': len(manifest), 'files': manifest}
            ),
        )
    finally:
        writer.close()
    return len(manifest)


async def _store(
    run: _Run,
    needs: Sequence[render_document.SlotNeed],
    sizes: dict[int, tuple[int, int]],
    path: Path,
    extra: dict[str, Any],
) -> dict[str, Any]:
    """Commit the part file, then record the output ``done``; a row that went meanwhile loses its file."""
    size = path.stat().st_size
    await asyncio.to_thread(run.store.commit, run.keys.part, run.keys.final)
    report = report_of(run.doc.layout, needs, sizes, extra.get('program'))
    async with run.ctx.session() as session:
        stored = await print_outputs.mark_output_done(
            session,
            run.output.output_key,
            store_key=run.keys.final,
            size_bytes=size,
            page_count=int(extra['pages']),
            report=json.dumps(report),
        )
    if not stored:
        await asyncio.to_thread(run.store.delete_prefix, run.keys.final)
        return {'skipped': 'the export was deleted while it ran'}
    await run.ctx.progress(1, 1, 'done', force=True)
    await sweep.queue_sweep(run.project)
    return {
        'bytes': size,
        'pages': int(extra['pages']),
        'media': run.output.media,
        'warnings': len(report['warnings']),
    }


async def _undo(run: _Run, code: str) -> None:
    """The export did not finish: its output is ``failed`` and no part or whole file of it stays."""
    for key in (run.keys.part, run.keys.final):
        with contextlib.suppress(OSError, ValueError):
            await asyncio.to_thread(run.store.delete_prefix, key)
    async with run.ctx.session() as session:
        await print_outputs.mark_output_failed(
            session, run.output.output_key, report=json.dumps({'failed': code})
        )


async def _forget(run: _Run) -> None:
    """Forget the crops this export cut: the ladder-size files that were missing when it asked. A crop that
    another feature wrote at the same name between the look and now is only a cache and is cut again on demand."""
    if not run.new_cuts:
        return
    names: dict[str, list[str]] = {}
    for cut in run.new_cuts:
        names.setdefault(cut.image_id, []).append(cut.name)
    try:
        await get_photo_path_client().forget_derived(current_project_key(), names=names)
    except PhotoPathUnavailableError:
        # nothing the person needs fails here: the files stay as a cache and are cut again on demand
        logger.warning('print_crops_not_forgotten', job_id=str(run.ctx.job_id), exc_info=True)
