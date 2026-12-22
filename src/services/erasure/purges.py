"""The two purges of a whole kind of data, subjects of job ``library_erasure`` (ruling M9).

``faces_all``: every face of the project, then every person entity of it. A chunk of at most
``runner.CHUNK`` faces is one transaction in the guard of the project's row (the faces locked
``FOR UPDATE`` at rank 7, their vectors, claims, person operations and explicit entries, then the rows, which hold the
blink and smile scores; their crop files go after the commit). The same chunk deletes up to ``runner.CHUNK``
``photo_face_traits`` rows (the counts made from those scores, which a photo with no face has too) and the
``face_expressions`` ledger rows of their photos, so a later switch-on judges the faces again. Then chunks of person entities (their operations, the
smart-album clauses that name them, the entity rows), then the phone hints of the faces' kind (the capture
quality a phone read in a face). The photos stay.

``text_all``: every ``text_lines`` row of the project in chunks; each chunk rebuilds the word-search
copy of the photos that lost text in the same transaction, so no search document keeps the text. The text
hints a phone read go after the lines, in chunks.

Each subject ends in the runner's counts-only audit row (kind ``faces`` or ``ocr``) and is resumable
from the job's row: a finished chunk is gone, so the next pass reads the next rows.
"""

from __future__ import annotations

import uuid
from typing import TYPE_CHECKING, Any

from src.db.repos import (
    erasure as repo,
    erasure_purges as purge_repo,
    phone_hints as hints_repo,
    search_copy,
)
from src.db.session import async_session_factory, deployment_tx
from src.domain.phone_hint_kinds import FACE_KINDS, TEXT_KINDS
from src.services.erasure import files, runner


if TYPE_CHECKING:
    from collections.abc import Awaitable, Callable

    from src.db.repos.projects import ProjectRow

FACE_COUNTS = (
    'faces',
    'persons',
    'operations',
    'smart_albums',
    'files',
    'phone_hints',
    'face_traits',
)
STOPPED_FACES_ON = 'faces_on'
"""The ``stopped`` value of a library's purge that met its face switch turned back on."""
TEXT_COUNTS = ('text_lines', 'phone_hints')


async def _face_chunk(project: ProjectRow, row: repo.JobRow) -> tuple[repo.JobRow, bool]:
    """One chunk of the project's faces; the row with its new numbers, and whether to go on."""
    async with async_session_factory()() as session, deployment_tx(session, runner.REASON):
        await repo.set_guard(session, row.id)
        faces = await purge_repo.lock_first_faces(session, project.id, runner.CHUNK)
        traits = await purge_repo.delete_face_traits(session, project.id, runner.CHUNK)
        if not faces and not traits:
            return row, False
        await purge_repo.forget_expressions_read(session, project.id, traits)
        moved, entries = (
            await runner.take_faces(
                session, project, faces, [], keep_faces=False, every_operation=True
            )
            if faces
            else ({'faces': 0, 'operations': 0}, [])
        )
        counts = runner.added(
            row.counts,
            faces=moved['faces'],
            operations=moved['operations'],
            face_traits=len(traits),
        )
        await repo.finish_chunk(session, project.id, row.id, counts, entries)
    pending = (*row.pending_files, *entries)
    return repo.JobRow(row.id, row.project_id, row.state, counts, pending), True


async def _person_chunk(project: ProjectRow, row: repo.JobRow) -> tuple[repo.JobRow, bool]:
    """One chunk of the project's person entities, once no face names them."""
    async with async_session_factory()() as session, deployment_tx(session, runner.REASON):
        await repo.set_guard(session, row.id)
        await repo.lock_people(session, project.lock_key)
        page = await purge_repo.person_page(session, project.id, runner.CHUNK)
        locked = await repo.lock_entities_for_erase(session, project.id, page)
        if not locked:
            return row, False
        counts = runner.added(
            row.counts, **await runner.delete_person_rows(session, project, locked)
        )
        await repo.finish_chunk(session, project.id, row.id, counts, [])
    return repo.JobRow(row.id, row.project_id, row.state, counts, row.pending_files), True


async def _text_chunk(project: ProjectRow, row: repo.JobRow) -> tuple[repo.JobRow, bool]:
    """One chunk of the project's text lines, the search copy and the text-read ledger row of the photos
    that lost text."""
    async with async_session_factory()() as session, deployment_tx(session, runner.REASON):
        await repo.set_guard(session, row.id)
        photos = await purge_repo.delete_text_lines(session, project.id, runner.CHUNK)
        if not photos:
            return row, False
        await purge_repo.clear_text_read(session, project.id, photos)
        await search_copy.refresh(session, photos)
        counts = runner.added(row.counts, text_lines=len(photos))
        await repo.finish_chunk(session, project.id, row.id, counts, [])
    return repo.JobRow(row.id, row.project_id, row.state, counts, row.pending_files), True


def _hint_chunk(
    kinds: frozenset[str],
) -> Callable[[ProjectRow, repo.JobRow], Awaitable[tuple[repo.JobRow, bool]]]:
    """The chunk of the project's phone hints of ``kinds``: what a switch that is off must not leave behind."""

    async def chunk(project: ProjectRow, row: repo.JobRow) -> tuple[repo.JobRow, bool]:
        async with async_session_factory()() as session, deployment_tx(session, runner.REASON):
            await repo.set_guard(session, row.id)
            n = await hints_repo.delete_kinds(session, project.id, kinds, runner.CHUNK)
            if not n:
                return row, False
            counts = runner.added(row.counts, phone_hints=n)
            await repo.finish_chunk(session, project.id, row.id, counts, [])
        return repo.JobRow(row.id, row.project_id, row.state, counts, row.pending_files), True

    return chunk


_face_hint_chunk = _hint_chunk(FACE_KINDS)
_text_hint_chunk = _hint_chunk(TEXT_KINDS)


async def _totals(job_id: uuid.UUID, names: tuple[str, ...]) -> dict[str, Any]:
    async with async_session_factory()() as session, deployment_tx(session, runner.REASON):
        return dict(runner.sum_rows(await repo.job_rows(session, job_id), names))


async def library_faces_on(project_id: uuid.UUID) -> bool:
    """Whether face recognition is on for the library now (the deployment's switch and the library's):
    the guard of a purge started for one library, which must never empty what recognition refills."""
    from src.services.library.people import face_switch

    return face_switch.faces_on(await face_switch.library_values(project_id))


async def _faces_and_files(project: ProjectRow, row: repo.JobRow) -> tuple[repo.JobRow, bool]:
    row, more = await _face_chunk(project, row)
    return await files.remove_pending(project, row), more


async def _slices(
    chunk: Callable[[ProjectRow, repo.JobRow], Awaitable[tuple[repo.JobRow, bool]]],
    project: ProjectRow,
    row: repo.JobRow,
    stop_if: Callable[[uuid.UUID], Awaitable[bool]] | None,
    progress: runner.Progress | None,
) -> tuple[repo.JobRow, bool]:
    """Run ``chunk`` until none is left; ``(row, stopped)``. ``stop_if`` is asked before every slice."""
    more = True
    while more:
        if stop_if is not None and await stop_if(project.id):
            return row, True
        row, more = await chunk(project, row)
        if progress is not None:
            await progress(row.counts.get('faces', 0), None, 'faces')
    return row, False


async def erase_all_faces(
    job_id: uuid.UUID,
    project_id: uuid.UUID,
    *,
    stop_if: Callable[[uuid.UUID], Awaitable[bool]] | None = None,
    progress: runner.Progress | None = None,
) -> dict[str, Any]:
    """Erase every face and person entity of the project; the numbers of the job.

    ``stop_if`` is asked before every slice (the first included): when it answers true the job ends
    cleanly with what it has removed so far and ``stopped`` in its numbers, writes no audit row of a
    finished purge, and leaves its rows for a later run to continue.
    """
    project = await runner.project_of(project_id)
    row = await runner.open_row(job_id, project_id, runner.FACES_ALL)
    if row.state == repo.RUNNING:
        row = await files.remove_pending(project, row)
        for chunk in (_faces_and_files, _person_chunk, _face_hint_chunk):
            row, stopped = await _slices(chunk, project, row, stop_if, progress)
            if stopped:
                return {**await _totals(job_id, FACE_COUNTS), 'stopped': STOPPED_FACES_ON}
        await runner.finish(job_id, 'faces', FACE_COUNTS)
    return await _totals(job_id, FACE_COUNTS)


async def erase_all_text(
    job_id: uuid.UUID, project_id: uuid.UUID, *, progress: runner.Progress | None = None
) -> dict[str, Any]:
    """Erase every text line of the project; the numbers of the job."""
    project = await runner.project_of(project_id)
    row = await runner.open_row(job_id, project_id, runner.TEXT_ALL)
    if row.state == repo.RUNNING:
        for chunk in (_text_chunk, _text_hint_chunk):
            more = True
            while more:
                row, more = await chunk(project, row)
                if progress is not None:
                    await progress(row.counts.get('text_lines', 0), None, 'text')
        await runner.finish(job_id, 'ocr', TEXT_COUNTS)
    return await _totals(job_id, TEXT_COUNTS)
