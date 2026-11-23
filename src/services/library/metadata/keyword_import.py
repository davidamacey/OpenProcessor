"""The keywords a file carried become keywords of the library.

The capture reader stores each photo's keywords as paths (``Travel/Portugal``) in
``photo_capture.keywords_read``. This walks the photos by key, above a mark, a page at a time: an
unknown path becomes a machine keyword (``create_machine_entity``, its hierarchy from the path), the
file's keywords of the page become photo edges of the capture reader, and the memberships of the
pairs are refolded (``store_memberships``), so a person's ``member_removed`` still beats the file. A
keyword a person deleted stays deleted, a merged one follows its merge. An edge a re-read no longer
supports is removed. Each page is one transaction and re-running a page changes nothing.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

from src.db.repos import library_keywords as repo
from src.db.repos.entities import keyword_key_by_name
from src.db.repos.gallery_state import create_machine_entity, store_memberships
from src.db.repos.results import ResultWrite, upsert_results
from src.db.session import async_session_factory, project_tx
from src.domain.fold_entity import entity_name_key
from src.services.library.metadata.keywords import refresh_search
from src.services.source_backfill.capture import capture_analyser


if TYPE_CHECKING:
    import uuid

    from sqlalchemy.ext.asyncio import AsyncSession

PAGE = 1000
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
) -> tuple[ImportResult, list[int]] | None:
    """One page in the caller's transaction (``project_tx``); the result and its photos, or ``None``
    past the last photo that carries keywords."""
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
    return ImportResult(rows[-1][0], len(rows), resolver.created, len(wanted)), photos


async def import_read_keywords(project: uuid.UUID, *, after: int = 0) -> ImportResult:
    """Walk every photo above ``after`` page by page; the totals of the run and the mark to resume
    from. The search copy of each page's photos is refreshed after its transaction commits."""
    mark, photos, created, edges = after, 0, 0, 0
    while True:
        async with async_session_factory()() as session, project_tx(session, project):
            page = await import_page(session, project, mark)
        if page is None:
            return ImportResult(mark, photos, created, edges)
        result, page_photos = page
        await refresh_search(project, page_photos)
        mark = result.mark
        photos += result.photos
        created += result.keywords_created
        edges += result.edges
