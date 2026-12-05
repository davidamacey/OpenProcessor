"""``/query/duplicates`` on the built-in ``core`` library: the dedup groups of its current
image-level near-duplicate run.

The run is the library's own (:mod:`src.services.near_duplicates`); a run made in the space of the
other encoder (``run.space`` differs from the primary frame space) is never served, it answers as
"no run yet". A group id on the wire is the group's lineage uuid. A page is found by a keyset walk
over ``(member_count DESC, lineage_id)`` (ruling M7): ``page * size`` is capped, nothing is
``OFFSET``-ed. Totals come from the run's own counters and the photo summary view.
"""

from __future__ import annotations

import uuid
from dataclasses import dataclass
from typing import TYPE_CHECKING, Final

from src.config.project_context import current_project_id
from src.db.repos import core_reads as photo_reads, near_dup as repo
from src.db.session import project_tx
from src.domain.embedding_spaces import Target
from src.domain.wire_ids import parse_dashed, public_image_id
from src.services.core_paging import keyset_page
from src.services.core_search import image_path_of
from src.services.embedding_spaces.resolve import embedding_space
from src.services.library.exclusion_filters import view_filter
from src.services.near_duplicates.status import MIN_GROUP_SIZE, viewed_groups, visible_members


if TYPE_CHECKING:
    from sqlalchemy.ext.asyncio import AsyncSession

LEVEL: Final = 'image'
PURPOSE: Final = 'dedup'


@dataclass(frozen=True)
class GroupView:
    group_id: str
    primary_image_id: str
    primary_image_path: str
    member_count: int


@dataclass(frozen=True)
class MemberView:
    image_id: str
    image_path: str
    is_primary: bool
    duplicate_score: float
    width: int
    height: int
    indexed_at: str


@dataclass(frozen=True)
class DuplicateStats:
    total_images: int
    grouped_images: int
    duplicate_groups: int


async def _current_run(session: AsyncSession, project: uuid.UUID) -> repo.RunRow | None:
    """The image-level run, when it was made in the space the library searches now."""
    space = await embedding_space(Target.FRAME)
    run = await repo.current_run(session, project, LEVEL)
    return run if run is not None and run.space == space.space_key else None


async def stats(session: AsyncSession) -> DuplicateStats:
    """The run's counters beside the library's photo count; zeros while no run is served. While a
    hide rule is enabled, the photos, groups and grouped members are those in view: a group counts
    when at least :data:`MIN_GROUP_SIZE` of its members are, as the groups list shows it. Each is the
    stored total less what the hidden photos take out of it, read at a cost that follows them."""
    project = current_project_id()
    async with project_tx(session, project):
        run = await _current_run(session, project)
        view = await view_filter(session, project)
        counts = await photo_reads.stats_counts(session, project, view.left_out, view.params)
        if run is not None and view.applies:
            groups_gone, members_gone = await repo.group_totals_left_out(
                session, run.id, PURPOSE, MIN_GROUP_SIZE, view.left_out, view.params
            )
            return DuplicateStats(
                counts.photos, run.grouped_members - members_gone, run.dedup_groups - groups_gone
            )
    if run is None:
        return DuplicateStats(counts.photos, 0, 0)
    return DuplicateStats(counts.photos, run.grouped_members, run.dedup_groups)


async def groups(session: AsyncSession, page: int, size: int, min_size: int) -> list[GroupView]:
    """One page of the dedup groups, largest first (the representative is the primary image)."""
    project = current_project_id()
    async with project_tx(session, project):
        run = await _current_run(session, project)
        if run is None:
            return []
        rows = await keyset_page(
            lambda after, limit: repo.page_groups(
                session,
                run.id,
                purpose=PURPOSE,
                min_size=min_size,
                has_holdout=None,
                after=after,
                limit=limit,
            ),
            lambda row: (row.member_count, row.lineage_id),
            page=page,
            size=size,
        )
        rows = await viewed_groups(session, project, LEVEL, run.id, PURPOSE, rows)
        photos = await photo_reads.photos_by_keys(
            session, project, [r.representative_id for r in rows]
        )
    views = []
    for r in rows:
        if (photo := photos.get(r.representative_id)) is None:
            continue
        views.append(
            GroupView(
                str(r.lineage_id),
                public_image_id(photo.source_identifier, photo.image_id),
                image_path_of(photo),
                r.member_count,
            )
        )
    return views


async def group_members(session: AsyncSession, group_id: str) -> list[MemberView] | None:
    """Every member of one group, the primary first then by similarity to it; ``None`` for a group
    the current run does not hold (a malformed id is no group)."""
    lineage = parse_dashed(group_id)
    if lineage is None:
        return None
    project = current_project_id()
    async with project_tx(session, project):
        run = await _current_run(session, project)
        found = (
            None
            if run is None
            else await repo.group_with_members(session, run.id, lineage, PURPOSE)
        )
        if found is None:
            return None
        _summary, every = found
        kept = await visible_members(session, project, LEVEL, [k for k, _r, _c in every])
        keyed = [m for m in every if m[0] in kept]
        if len(keyed) < MIN_GROUP_SIZE:
            return None
        photos = await photo_reads.photos_by_keys(session, project, [k for k, _r, _c in keyed])
    views = []
    for key, is_rep, cosine in sorted(keyed, key=lambda m: (not m[1], -m[2], m[0])):
        if (photo := photos.get(key)) is None:
            continue
        views.append(
            MemberView(
                public_image_id(photo.source_identifier, photo.image_id),
                image_path_of(photo),
                is_rep,
                cosine,
                photo.width,
                photo.height,
                photo.created_at.isoformat(),
            )
        )
    return views
