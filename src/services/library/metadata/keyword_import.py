"""The keywords a file carried become keywords of the library.

The capture reader stores each photo's keywords as paths (``Travel/Portugal``) in
``photo_capture.keywords_read``. This walks the photos by key, above a mark, a page at a time: an
unknown path becomes a machine keyword (``create_machine_entity``, its hierarchy from the path), the
file's keywords of the page become photo edges of the capture reader, and the memberships of the
pairs are refolded (``store_memberships``, which also refreshes the photos' search copy), so a
person's ``member_removed`` still beats the file. A
keyword a person deleted stays deleted, a merged one follows its merge. An edge a re-read no longer
supports is removed. Each page is one transaction and re-running a page changes nothing.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

from src.db.repos import library_keywords as repo, library_report as report_repo
from src.db.repos.entities import keyword_key_by_name
from src.db.repos.gallery_state import create_machine_entity, store_memberships
from src.db.repos.results import ResultWrite, upsert_results
from src.db.session import async_session_factory, project_tx
from src.domain.fold_entity import entity_name_key
from src.services.jobs.bound import bound_job_project
from src.services.source_backfill.capture import capture_analyser


if TYPE_CHECKING:
    import uuid
    from typing import Any

    from sqlalchemy.ext.asyncio import AsyncSession

    from src.tasks.runtime.context import JobContext

PAGE = 1000
KIND = 'library_keyword_import'
SEPARATOR = '/'


@dataclass(frozen=True)
class ImportResult:
    mark: int
    """The last photo key walked: the next run starts above it."""
    photos: int
    keywords_created: int
    edges: int


def _names(path: str) -> list[str]:
    return [n for n in (' '.join(p.split()) for p in path.split(SEPARATOR)) if n]


class _Resolver:
    """Path to keyword key within one page: a level looked up once, created when it is unknown."""

    def __init__(self, session: AsyncSession, project: uuid.UUID, analyser_id: int) -> None:
        self.session = session
        self.project = project
        self.analyser_id = analyser_id
        self.levels: dict[tuple[int | None, str], int | None] = {}
        self.created = 0

    async def level(self, parent: int | None, name: str) -> int | None:
        """The keyword ``name`` under ``parent``: ``None`` when a person deleted it."""
        key = (parent, entity_name_key(name))
        if key in self.levels:
            return self.levels[key]
        found = await keyword_key_by_name(self.session, self.project, key[1], parent)
        resolved: int | None
        if found is None:
            made = await create_machine_entity(
                self.session,
                self.project,
                'keyword',
                name,
                {'analyser_id': self.analyser_id, 'parent_key': parent},
            )
            self.created += 1
            resolved = made.entity_key
        else:
            row = (await repo.keyword_rows(self.session, [found]))[found]
            resolved = None if row.hidden else (row.merged_into or row.entity_key)
        self.levels[key] = resolved
        return resolved

    async def path(self, path: str) -> int | None:
        parent: int | None = None
        for name in _names(path):
            parent = await self.level(parent, name)
            if parent is None:
                return None
        return parent


async def import_page(
    session: AsyncSession, project: uuid.UUID, after: int, limit: int = PAGE
) -> ImportResult | None:
    """One page in the caller's transaction (``project_tx``); the result, or ``None`` past the last
    photo that carries keywords."""
    rows = await repo.read_keywords_page(session, project, after, limit)
    if not rows:
        return None
    resolver = _Resolver(session, project, await capture_analyser(session))
    wanted: set[tuple[int, int]] = set()
    for photo_key, paths in rows:
        for path in paths:
            keyword = await resolver.path(path)
            if keyword is not None:
                wanted.add((keyword, photo_key))
    photos = [p for p, _k in rows]
    earlier = await repo.reader_edges(session, project, photos)
    stale = sorted(earlier - wanted)
    await repo.lock_for_refold(session, sorted({k for k, _p in wanted | earlier}), photos)
    await repo.delete_reader_edges(session, stale)
    await upsert_results(
        session,
        project,
        [
            ResultWrite(
                'entity_edges',
                [
                    {
                        'entity_key': k,
                        'subject_kind': 'photo',
                        'subject_key': p,
                        'analyser_id': resolver.analyser_id,
                        'weight': None,
                    }
                    for k, p in sorted(wanted)
                ],
            )
        ],
    )
    await store_memberships(session, project, sorted(wanted | set(stale)))
    return ImportResult(rows[-1][0], len(rows), resolver.created, len(wanted))


async def import_read_keywords(project: uuid.UUID, *, after: int = 0) -> ImportResult:
    """Walk every photo above ``after`` page by page; the totals of the run and the mark to resume
    from."""
    mark, photos, created, edges = after, 0, 0, 0
    while True:
        async with async_session_factory()() as session, project_tx(session, project):
            page = await import_page(session, project, mark)
        if page is None:
            return ImportResult(mark, photos, created, edges)
        mark = page.mark
        photos += page.photos
        created += page.keywords_created
        edges += page.edges


async def mark_of_last_run(session: AsyncSession, project: uuid.UUID) -> tuple[int, int]:
    """``(the photo key the last finished run stopped at, the capture reader's analyser id)``. The
    mark is 0 when no run finished or the reader's version changed since (a new version re-reads
    every photo, so every photo is walked again)."""
    analyser = await capture_analyser(session)
    stored = await report_repo.newest_result(session, project, KIND)
    if stored is None or stored.get('analyser_id') != analyser:
        return 0, analyser
    return int(stored['mark']), analyser


async def has_new_photos(session: AsyncSession, project: uuid.UUID) -> bool:
    """Whether a photo above the last run's mark has a capture row (one indexed ``max`` read)."""
    mark, _analyser = await mark_of_last_run(session, project)
    newest = await report_repo.newest_capture_key(session, project)
    return newest is not None and newest > mark


async def run_job(ctx: JobContext) -> dict[str, Any]:
    """``library_keyword_import``: walk the photos above the stored mark; the result is the next mark."""
    async with bound_job_project(ctx) as project:
        async with async_session_factory()() as session, project_tx(session, project):
            after, analyser = await mark_of_last_run(session, project)
        done = await import_read_keywords(project, after=after)
    return {
        'mark': done.mark,
        'analyser_id': analyser,
        'photos': done.photos,
        'keywords_created': done.keywords_created,
        'edges': done.edges,
    }
