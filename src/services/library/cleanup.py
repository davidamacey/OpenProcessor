"""The clean-up page: what takes space and what the person may not need (chapter 9, row I6).

Five categories, each a count (stopped at the list cap, as lists are), the bytes it holds, what emptying
the trash frees (uploaded originals) apart from what quarantine only moves (folder originals, when the
library's ``quarantine`` setting is on; with it off they stay where they lie), a served sentence, and the
filter that opens its list. The photo categories are the timeline read through the one query builder
(``query.build``) with the served filter and the timeline's own defaults (``timeline.defaulted``), so a
count equals the list the filter opens: near copies (the rule field ``cleanup`` of the stacks family),
utility photos (the rule field ``utility``: every active utility meaning, whiteboards a meaning of their
own) and blurry photos (``quality = 'low'``). Large videos are read by ``ix_library_videos_size``; files
on the folders that repeat a stored photo by the project's folder sources (they are never trashed: the
product never removes a file on the person's folders).
"""

from __future__ import annotations

import json
import uuid
from pathlib import PurePosixPath
from typing import TYPE_CHECKING

from src.config.curation_accessors import get_curation_config
from src.config.storage import source_root_folders
from src.db.repos import library_cleanup as repo
from src.db.session import project_tx
from src.domain.cleanup import LARGE_VIDEO_BYTES
from src.domain.cleanup_words import CATEGORY_TITLES, DUPLICATE_FILES_SENTENCE, space_sentence
from src.domain.list_totals import TOTAL_CAP, Total
from src.domain.wire_ids import parse_dashed, to_wire
from src.schemas.curation.library_organise import LibraryFilter
from src.schemas.curation.library_tidy import (
    Cleanup,
    CleanupCategory,
    CleanupKind,
    DuplicateFile,
    DuplicateFiles,
)
from src.services.curation.list_cursor import CursorError, decode_cursor, encode_cursor
from src.services.library import query, settings, timeline


if TYPE_CHECKING:
    from collections.abc import Mapping

    from sqlalchemy.ext.asyncio import AsyncSession

CATEGORY_BUDGET_MS = 200
"""Each category's read inside the request; one that runs over serves ``count_unknown`` (measured at the
gate on 500,000 photos; a category that misses it there moves under a job)."""
DUPLICATES_SORT_ID = 'library_duplicate_files'


def _rule(field: str) -> str:
    return json.dumps({'match': 'all', 'rules': [{'field': field, 'op': 'is', 'value': True}]})


CATEGORY_FILTERS: Mapping[CleanupKind, LibraryFilter] = {
    'near_copies': LibraryFilter(rule=_rule('cleanup'), collapse_stacks=False),
    'utility': LibraryFilter(rule=_rule('utility'), collapse_stacks=False),
    'blurry': LibraryFilter(quality='low', collapse_stacks=False),
}
"""The filter that opens each photo category's list. Every one shows a stack's photos one by one
(``collapse_stacks`` false): the near-copy list is made of the photos a collapsed list hides."""


def _category(
    kind: CleanupKind,
    totals: repo.Totals,
    *,
    quarantine: bool,
    filter_: LibraryFilter | None,
    sentence: str | None = None,
) -> CleanupCategory:
    total = Total.not_counted() if totals.unknown else Total.of_count(totals.n, TOTAL_CAP)
    moved = totals.folders if quarantine else 0
    return CleanupCategory(
        kind=kind,
        title=CATEGORY_TITLES[kind],
        count=total.n,
        count_capped=total.capped,
        count_unknown=total.unknown,
        bytes=totals.bytes,
        bytes_freed=totals.uploaded,
        bytes_moved=moved,
        sentence=sentence
        or space_sentence(
            freed=totals.uploaded,
            moved=moved,
            folders=totals.folders,
            quarantine=quarantine,
            at_least=total.capped,
        ),
        filter=filter_,
    )


def _roots() -> dict[str, str]:
    return {name: str(path) for name, path in source_root_folders(get_curation_config()).items()}


async def _photo_totals(session: AsyncSession, project: uuid.UUID, f: LibraryFilter) -> repo.Totals:
    spec = query.spec_of(f)
    scope = await timeline.scope_for(session, project, spec)
    built = query.build(scope, query.ListSpec(timeline.defaulted(scope, spec)))
    return await repo.category_totals(
        session,
        built.where,
        built.params,
        cap=TOTAL_CAP + 1,
        budget_ms=CATEGORY_BUDGET_MS,
        joins=built.joins,
    )


async def get_cleanup(session: AsyncSession, project: uuid.UUID) -> Cleanup:
    """``GET {L}/cleanup``: the five categories in the order the page shows them."""
    async with project_tx(session, project):
        quarantine = (await settings.read_values(session, project)).quarantine
        duplicates = await repo.duplicate_files_totals(
            session, project, _roots(), cap=TOTAL_CAP + 1, budget_ms=CATEGORY_BUDGET_MS
        )
        photos = {
            kind: await _photo_totals(session, project, f) for kind, f in CATEGORY_FILTERS.items()
        }
        videos = await repo.large_video_totals(
            session,
            project,
            min_bytes=LARGE_VIDEO_BYTES,
            cap=TOTAL_CAP + 1,
            budget_ms=CATEGORY_BUDGET_MS,
        )
    return Cleanup(
        categories=[
            _category(
                'duplicate_files',
                duplicates,
                quarantine=quarantine,
                filter_=None,
                sentence=DUPLICATE_FILES_SENTENCE,
            ),
            *(
                _category(kind, photos[kind], quarantine=quarantine, filter_=CATEGORY_FILTERS[kind])
                for kind in CATEGORY_FILTERS
            ),
            _category('large_videos', videos, quarantine=quarantine, filter_=None),
        ]
    )


def _after(cursor: str | None) -> tuple[uuid.UUID, str, str] | None:
    if cursor is None:
        return None
    values = decode_cursor(cursor, sort_id=DUPLICATES_SORT_ID)
    try:
        lineage, name, sha = parse_dashed(values[0]), str(values[1]), str(values[2])
    except (IndexError, TypeError) as exc:
        msg = 'cursor is not one the duplicate files list served'
        raise CursorError(msg) from exc
    if lineage is None:
        msg = 'cursor is not one the duplicate files list served'
        raise CursorError(msg)
    return lineage, name, sha


def _relative(row: repo.DuplicateRow) -> str:
    """The file's path under its source folder (the whole path when the folder is not its prefix)."""
    path = PurePosixPath(row.file_key.partition(repo.VERSION_SEP)[0])
    folder = PurePosixPath(row.source_path or '/')
    return str(path.relative_to(folder)) if path.is_relative_to(folder) else str(path)


async def duplicate_files(
    session: AsyncSession, project: uuid.UUID, *, cursor: str | None, limit: int
) -> DuplicateFiles:
    """``GET {L}/cleanup/duplicate_files``: files on the watched folders that repeat a photo stored from
    another file, by source, photo and file; each file's size is the stored photo's (the same bytes).

    Raises:
        CursorError: the cursor is garbage or belongs to another list (400).
    """
    after = _after(cursor)
    roots = _roots()
    async with project_tx(session, project):
        total = query.carried_total(cursor, DUPLICATES_SORT_ID)
        if total is None:
            counted = await repo.duplicate_files_totals(
                session, project, roots, cap=TOTAL_CAP + 1, budget_ms=CATEGORY_BUDGET_MS
            )
            total = Total.not_counted() if counted.unknown else Total.of_count(counted.n, TOTAL_CAP)
        rows = await repo.duplicate_files_page(session, project, roots, after, limit + 1)
    page = rows[:limit]
    last = page[-1] if len(rows) > limit else None
    return DuplicateFiles(
        files=[
            DuplicateFile(
                image_id=to_wire(r.image_id),
                source_name=r.source_name,
                path=_relative(r),
                size_bytes=r.size_bytes,
            )
            for r in page
        ],
        sentence=DUPLICATE_FILES_SENTENCE,
        next_cursor=None
        if last is None
        else encode_cursor(
            DUPLICATES_SORT_ID,
            [str(last.source_id), last.file_image, last.file_key],
            carry=total.as_wire(),
        ),
        **total.as_wire(),
    )
