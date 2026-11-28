"""``GET {L}/folders``: the folder tree of the originals, one level at a time.

A folder is a prefix of the stored key (``src.db.queries.library_filter.folders``); there is no folder
table. The top level lists each folder source by its name (its root, ``source/<root>/<relative>/``) and one
node "Uploads" (the store's originals, ``store/``, content-addressed: no subfolders). A folder's children
are its subfolders in byte order, read by a loose index scan (:mod:`src.db.repos.library_folders`), at
most ``PAGE`` a page, paged by the last child's name. A photo directly in a folder is counted in the
folder, not listed: the wire node says nothing of a file, and opening a node is the timeline with
``folder`` set to its ``path``.

Counts are stored photos in the folder and below, stopped at ``TOTAL_CAP`` (``count_capped``), read for
the whole page in one statement inside ``PAGE_COUNT_BUDGET_MS`` (``count_unknown`` on every node when it
ran over). Videos are not counted; a served sentence says where they are. A folder opened by the person
also serves the number the timeline shows for it under the view rules, with a served note when the two
differ.
"""

from __future__ import annotations

import asyncio
from dataclasses import dataclass
from typing import TYPE_CHECKING, Final

from src.db.queries.library_filter.folders import prefix_end
from src.db.repos import library_folders as reads
from src.db.session import project_tx
from src.domain.library_filter import LibraryFilterSpec
from src.domain.list_totals import TOTAL_CAP, Total
from src.schemas.curation.library_organise import FolderNode, Folders
from src.services.curation.bulk_ingest.sources import list_sources
from src.services.curation.list_cursor import CursorError, decode_cursor, encode_cursor
from src.services.library import query, source_scan, timeline


if TYPE_CHECKING:
    import uuid

    from sqlalchemy.ext.asyncio import AsyncSession

PAGE: Final = 500
# One statement counts a whole page of folders, each up to the cap; a page of 500 big folders reads about
# 5 million index entries. Not measured yet (owed to the gate's bench window).
PAGE_COUNT_BUDGET_MS: Final = 2_000
UPLOADS_NAME: Final = 'Uploads'
UPLOADS_PATH: Final = 'store/'
VIDEOS_SENTENCE: Final = 'Counts are photos; videos in the same folders are on the videos page.'
NOT_FOUND_SENTENCE: Final = 'That folder is not under any of your folder sources or your uploads, so there is nothing to list.'


class FolderNotFoundError(LookupError):
    """The path is under no folder source and not the uploads (the route answers 404)."""


@dataclass(frozen=True)
class Root:
    """A top-level node: its served name and its key prefix (ends in ``/``)."""

    name: str
    path: str


def clean_path(raw: str) -> str | None:
    """``raw`` as a folder prefix (parts joined by ``/``, ending in ``/``; ``''`` is the top level), or
    ``None`` when a part is empty, ``.`` or ``..``, or holds a backslash or a NUL: no stored key has one."""
    if not raw:
        return ''
    parts = raw.removesuffix('/').split('/')
    if any(not p or p in {'.', '..'} or '\\' in p or '\x00' in p for p in parts):
        return None
    return '/'.join(parts) + '/'


def own_range(path: str) -> tuple[str, str]:
    """``(low, high)``: the keys that start with the folder ``path`` (ends in ``/``)."""
    return path, prefix_end(path)


async def _roots() -> list[Root]:
    """The folder sources of the bound library by name, then the uploads."""
    found: list[Root] = []
    for source in await list_sources():
        if source.backend != 'folder':
            continue
        root = await asyncio.to_thread(source_scan.root_of, source)
        if root is not None:
            found.append(Root(source.name, root.prefix))
    found.sort(key=lambda r: (r.name, r.path))
    return [*found, Root(UPLOADS_NAME, UPLOADS_PATH)]


def _holding(roots: list[Root], path: str) -> Root | None:
    return next((r for r in roots if path.startswith(r.path)), None)


def _after(cursor: str | None, sort_id: str) -> str | None:
    if cursor is None:
        return None
    after = decode_cursor(cursor, sort_id=sort_id)
    if len(after) != 1 or not isinstance(after[0], str) or not after[0] or '/' in after[0]:
        msg = 'cursor is not one this route served'
        raise CursorError(msg)
    return after[0]


def _total_of(count: reads.FolderCount | None) -> Total:
    if count is None:
        return Total.not_counted()
    return Total.of_count(count.n, TOTAL_CAP)


def timeline_note(held: Total, shown: Total) -> str | None:
    """The sentence that says why the timeline shows fewer photos than the folder holds, ``None`` when
    the two agree or either did not finish counting."""
    if held.unknown or shown.unknown or (held.n, held.capped) == (shown.n, shown.capped):
        return None
    return (
        f'The folder holds {_words(held)} photos and the timeline shows {_words(shown)}: the timeline '
        'leaves out photos in the trash, archived or hidden ones, repeats of a stack of near-copies '
        'and anything your views hide.'
    )


def _words(total: Total) -> str:
    return f'{total.n:,}+' if total.capped else f'{total.n:,}'


async def _children(
    session: AsyncSession,
    project_id: uuid.UUID,
    roots: list[Root],
    path: str,
    cursor: str | None,
) -> tuple[list[tuple[str, str]], str | None]:
    """The page of ``(name, path)`` children and the cursor of the next page (``None`` at the end)."""
    if path == '':
        return [(r.name, r.path) for r in roots], None
    if path.startswith(UPLOADS_PATH):
        return [], None
    sort_id = f'folders:{path}'
    after = _after(cursor, sort_id)
    names = await reads.child_names(
        session, project_id, base=path, after=after, high=prefix_end(path), limit=PAGE + 1
    )
    page = names[:PAGE]
    more = encode_cursor(sort_id, [page[-1]]) if len(names) > PAGE else None
    return [(n, f'{path}{n}/') for n in page], more


async def list_folders(
    session: AsyncSession, project_id: uuid.UUID, raw_path: str, cursor: str | None
) -> Folders:
    """One page of the children of the folder ``raw_path`` (``''``: the top level).

    Raises:
        FolderNotFoundError: the path is under no root (404).
        CursorError: a foreign cursor (400).
    """
    path = clean_path(raw_path)
    roots = await _roots()
    if path is None or (path != '' and _holding(roots, path) is None):
        raise FolderNotFoundError(NOT_FOUND_SENTENCE)
    async with project_tx(session, project_id):
        children, next_cursor = await _children(session, project_id, roots, path, cursor)
        ranges = [own_range(child_path) for _, child_path in children]
        if path != '':
            ranges.append(own_range(path))
        counted = await reads.folder_counts(
            session, project_id, ranges, cap_plus=TOTAL_CAP + 1, budget_ms=PAGE_COUNT_BUDGET_MS
        )
        shown = None if path == '' else await _timeline_total(session, project_id, path)
    counts: list[reads.FolderCount | None] = (
        [None] * len(ranges) if counted is None else list(counted)
    )
    nodes = [
        _node(name, child_path, count)
        for (name, child_path), count in zip(children, counts, strict=False)
    ]
    held = _total_of(counts[-1]) if path != '' else _sum_of(nodes)
    return Folders(
        path=path,
        folders=nodes,
        sentence=VIDEOS_SENTENCE,
        next_cursor=next_cursor,
        total=held.n,
        total_capped=held.capped,
        total_unknown=held.unknown,
        count_in_timeline=None if shown is None or shown.unknown else shown.n,
        count_in_timeline_capped=False if shown is None else shown.capped,
        timeline_note=None if shown is None else timeline_note(held, shown),
    )


def _node(name: str, path: str, count: reads.FolderCount | None) -> FolderNode:
    total = _total_of(count)
    uploads = path == UPLOADS_PATH
    return FolderNode(
        name=name,
        path=path,
        count=total.n,
        count_capped=total.capped,
        count_unknown=total.unknown,
        has_children=not uploads and (True if count is None else count.has_children),
    )


def _sum_of(nodes: list[FolderNode]) -> Total:
    """The photos of every top-level node, to the cap."""
    summed = Total.of_count(sum(n.count for n in nodes), TOTAL_CAP)
    return Total(
        summed.n,
        summed.capped or any(n.count_capped for n in nodes),
        any(n.count_unknown for n in nodes),
    )


async def _timeline_total(session: AsyncSession, project_id: uuid.UUID, path: str) -> Total:
    asked = LibraryFilterSpec(folder=path)
    scope = await timeline.scope_for(session, project_id, asked)
    return await query.count(session, scope, query.ListSpec(timeline.defaulted(scope, asked)))
