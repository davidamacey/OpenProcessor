"""The export routes of a print document: start one, read the newest, find its file.

``POST {L}/prints/{print_id}/export`` refuses a document that holds a photo that can no longer be printed
(``print_stale_slots``, with the pages) or has more pages or pictures than one file can hold
(``print_too_large``), both counted from the stored layout before any work; else it records an output
waiting for its job and starts ``library_print_export`` (one per library: a second start answers
``job_busy``). ``GET .../output`` serves the newest output as the rules stand now: an output of a document
that lost a photo reads ``stale`` at read time (not stored) with no ``file_url``. ``GET .../output/file``
applies the created-output rule itself, as the render file route does: a stale output is not served, the
sweep is queued and the answer is ``410 print_output_stale``; a file the sweep took answers
``410 print_output_swept``; before the file exists the answer is 404.
"""

from __future__ import annotations

import datetime as dt
import uuid
from typing import TYPE_CHECKING, Any, Final

from src.config.project_context import project_api_base
from src.core.store_response import content_disposition
from src.db.repos import jobs as jobs_repo, print_documents, print_outputs
from src.db.session import async_session_factory, project_tx
from src.domain import print_words as words
from src.domain.stored_file import StoredFile
from src.schemas.curation.library_prints import PrintOutput, PrintOutputStarted, PrintWarning
from src.services.jobs.service import start_job
from src.services.library.memories.eligibility import eligibility
from src.services.library.prints import render_document, stale, sweep
from src.services.library.zip_writer import entry_name
from src.services.rejections import rejection


if TYPE_CHECKING:
    from sqlalchemy.ext.asyncio import AsyncSession

JOB_KIND: Final = 'library_print_export'
_MEDIA_TYPES: Final = {'pdf': 'application/pdf', 'zip': 'application/zip'}
_ACTIVE: Final = ('queued', 'running')


def _wanted(print_id: str) -> uuid.UUID:
    try:
        return uuid.UUID(print_id)
    except ValueError:
        raise rejection(404, 'not_found', words.PRINT_NOT_FOUND) from None


async def _head(
    session: AsyncSession, project: uuid.UUID, print_id: str
) -> tuple[uuid.UUID, print_documents.DocumentHead]:
    wanted = _wanted(print_id)
    async with project_tx(session, project):
        head = await print_documents.head(session, project, wanted)
    if head is None:
        raise rejection(404, 'not_found', words.PRINT_NOT_FOUND)
    return wanted, head


async def start(session: AsyncSession, project: uuid.UUID, print_id: str) -> PrintOutputStarted:
    """``POST {L}/prints/{print_id}/export``: refuse what cannot be printed, else queue the export.

    Raises:
        RequestRejectedError: 404 for a document the library does not hold, 409 ``invalid_transition``
            for one that is not a draft, 422 ``print_stale_slots`` or ``print_too_large``, 409
            ``job_busy`` while another export of the library runs.
    """
    wanted, head = await _head(session, project, print_id)
    if head.state != 'draft':
        raise rejection(409, 'invalid_transition', words.NOT_EXPORTABLE)
    async with project_tx(session, project):
        doc = await print_documents.load_document(session, project, wanted)
    if doc is None:
        raise rejection(404, 'not_found', words.PRINT_NOT_FOUND)
    needs = render_document.slot_needs(doc.layout)
    pages = len(doc.layout['pages'])
    if pages > render_document.MAX_PAGES or len(needs) > render_document.MAX_IMAGES:
        raise rejection(
            422,
            'print_too_large',
            words.too_large(
                pages, len(needs), render_document.MAX_PAGES, render_document.MAX_IMAGES
            ),
        )
    async with async_session_factory()() as plain:
        rules = await eligibility(plain, project)
    async with project_tx(session, project):
        gone = await stale.stale_pages(session, project, rules, doc.layout)
    if gone:
        raise rejection(422, 'print_stale_slots', words.stale_slots(gone), pages=gone)
    media = 'zip' if doc.kind == 'prints' else 'pdf'
    made: dict[str, str] = {}

    async def insert(rows: AsyncSession, job: jobs_repo.JobRow) -> None:
        _key, made['output_id'] = await print_documents.insert_output(
            rows, project, doc.print_key, layout_revision=doc.revision, media=media, job_id=job.id
        )

    started = await start_job(
        session,
        JOB_KIND,
        project,
        params={'print_id': str(wanted)},
        requested_by='api',
        with_rows=insert,
    )
    return PrintOutputStarted(output_id=made['output_id'], job_id=str(started.job.id))


def _iso(moment: dt.datetime) -> str:
    return moment.astimezone(dt.UTC).strftime('%Y-%m-%dT%H:%M:%SZ')


def _warnings(report: dict[str, Any] | None) -> list[PrintWarning]:
    found = (report or {}).get('warnings', [])
    return [
        PrintWarning(
            code=w['code'],
            sentence=words.EXPORT_WARNING_WORDS[w['code']],
            page_id=w.get('page_id'),
            slot_id=w.get('slot_id'),
        )
        for w in found
        if w.get('code') in words.EXPORT_WARNING_WORDS
    ]


async def _is_stale(
    session: AsyncSession,
    project: uuid.UUID,
    head: print_documents.DocumentHead,
    output: print_documents.OutputRow,
) -> bool:
    """Whether a done output that still has its file belongs to a document that lost a photo or holds one the
    rules no longer allow."""
    if output.status != 'done' or output.file_deleted_at is not None:
        return False
    async with async_session_factory()() as plain:
        rules = await eligibility(plain, project)
    async with project_tx(session, project):
        return bool(
            await stale.stale_print_keys(
                session, project, rules, [stale.Held(head.print_key, head.n_photos)]
            )
        )


async def _newest(
    session: AsyncSession, project: uuid.UUID, print_id: str
) -> tuple[uuid.UUID, print_documents.DocumentHead, print_documents.OutputRow]:
    wanted, head = await _head(session, project, print_id)
    async with project_tx(session, project):
        output = await print_documents.newest_output(session, project, head.print_key)
    if output is None:
        raise rejection(404, 'not_found', words.NO_OUTPUT_YET)
    return wanted, head, output


async def _progress(session: AsyncSession, project: uuid.UUID, output: Any) -> float:
    if output.status == 'done':
        return 1.0
    if output.status != 'running' or output.job_id is None:
        return 0.0
    async with project_tx(session, project):
        row = await session.run_sync(lambda sync: jobs_repo.get(sync, output.job_id, project))
    seen = (row.progress or {}) if row is not None else {}
    total = seen.get('total')
    return min(1.0, seen.get('done', 0) / total) if total else 0.0


async def read(session: AsyncSession, project: uuid.UUID, print_id: str) -> PrintOutput:
    """``GET {L}/prints/{print_id}/output``: the newest output as the rules stand now.

    Raises:
        RequestRejectedError: 404 for a document the library does not hold or one never exported.
    """
    wanted, head, output = await _newest(session, project, print_id)
    gone = output.file_deleted_at is not None or await _is_stale(session, project, head, output)
    status = 'stale' if gone and output.status == 'done' else output.status
    url = f'{project_api_base()}/library/prints/{wanted}/output/file' if status == 'done' else None
    return PrintOutput(
        output_id=output.output_id,
        status=status,
        progress=await _progress(session, project, output),
        layout_revision=output.layout_revision,
        media=output.media,
        size_bytes=output.size_bytes,
        page_count=output.page_count,
        warnings=_warnings(output.report),
        file_url=url,
        created_at=_iso(output.created_at),
    )


def _download_name(title: str, media: str) -> str:
    return f'{entry_name(title) if title.strip() else "print"}.{media}'


async def file_of(session: AsyncSession, project: uuid.UUID, print_id: str) -> StoredFile:
    """``GET {L}/prints/{print_id}/output/file``: the stored file as a download.

    Raises:
        RequestRejectedError: 404 before the output is done, 410 ``print_output_swept`` after the sweep took
            the file, 410 ``print_output_stale`` (no byte is served and the sweep is queued) when a photo of
            the document was erased or may no longer be printed.
    """
    _wanted, head, output = await _newest(session, project, print_id)
    if output.status != 'done':
        raise rejection(404, 'not_found', words.OUTPUT_NOT_READY)
    if output.file_deleted_at is not None or output.output_key_store is None:
        raise rejection(410, 'print_output_swept', words.OUTPUT_SWEPT)
    if await _is_stale(session, project, head, output):
        await sweep.queue_sweep(project)
        raise rejection(410, 'print_output_stale', words.OUTPUT_STALE)
    async with project_tx(session, project):
        doc_title = await print_outputs.title_of(session, project, head.print_key)
    return StoredFile(
        output.output_key_store,
        _MEDIA_TYPES[output.media],
        {
            'content-disposition': content_disposition(_download_name(doc_title, output.media)),
            'cache-control': 'no-store',
        },
    )
