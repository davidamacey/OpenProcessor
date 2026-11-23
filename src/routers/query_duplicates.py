"""
Duplicate group routes of the data retrieval API, answered from the core library's current
image-level near-duplicate run.

- GET /query/duplicates - List duplicate groups
- GET /query/duplicates/stats - Duplicate detection statistics
- GET /query/duplicates/{group_id} - Get duplicate group members
"""

from typing import Annotated

from fastapi import APIRouter, Depends, Path, Query

from src.core.db_session import DbSessionDep
from src.routers.core_binding import bind_core
from src.schemas.query import (
    DuplicateGroupDetailResponse,
    DuplicateGroupMember,
    DuplicateGroupsResponse,
    DuplicateGroupSummary,
    DuplicateStatsResponse,
)
from src.services import core_duplicates
from src.services.core_paging import require_depth


router = APIRouter(dependencies=[Depends(bind_core)])


@router.get('/duplicates', response_model=DuplicateGroupsResponse)
async def list_duplicate_groups(
    session: DbSessionDep,
    page: Annotated[int, Query(ge=0, description='Page number (0-indexed)')] = 0,
    size: Annotated[int, Query(ge=1, le=100, description='Page size')] = 50,
    min_size: Annotated[int, Query(ge=2, description='Minimum group size')] = 2,
) -> DuplicateGroupsResponse:
    """
    List duplicate groups, largest first.

    The groups of the library's current near-duplicate run; each has a primary image (the most
    central member). `group_id` is the group's id in that run's lineage. A page is found by a
    keyset walk, so `page * size` is at most 10,000; a deeper page is a 400. While no run exists
    (or the run was made in another encoder's space) the list is empty.
    """
    require_depth(page, size)
    groups = await core_duplicates.groups(session, page, size, min_size)
    stats = await core_duplicates.stats(session)
    return DuplicateGroupsResponse(
        status='success',
        total_groups=stats.duplicate_groups,
        total_duplicates=stats.grouped_images,
        page=page,
        size=size,
        groups=[
            DuplicateGroupSummary(
                group_id=g.group_id,
                primary_image_id=g.primary_image_id,
                primary_image_path=g.primary_image_path,
                member_count=g.member_count,
            )
            for g in groups
        ],
    )


@router.get('/duplicates/stats', response_model=DuplicateStatsResponse)
async def get_duplicate_stats(session: DbSessionDep) -> DuplicateStatsResponse:
    """
    Duplicate detection statistics of the library's current near-duplicate run: the photos, how
    many sit in a duplicate group, the number of groups and their average size.
    """
    stats = await core_duplicates.stats(session)
    return DuplicateStatsResponse(
        status='success',
        total_images=stats.total_images,
        grouped_images=stats.grouped_images,
        ungrouped_images=max(0, stats.total_images - stats.grouped_images),
        duplicate_groups=stats.duplicate_groups,
        average_group_size=(
            stats.grouped_images / stats.duplicate_groups if stats.duplicate_groups else 0
        ),
    )


@router.get('/duplicates/{group_id}', response_model=DuplicateGroupDetailResponse)
async def get_duplicate_group(
    session: DbSessionDep,
    group_id: Annotated[str, Path(description='Duplicate group ID')],
) -> DuplicateGroupDetailResponse:
    """
    Members of a duplicate group: the primary first, then by similarity to it. A group the current
    run does not hold answers `status` `not_found`.
    """
    members = await core_duplicates.group_members(session, group_id)
    if not members:
        return DuplicateGroupDetailResponse(
            status='not_found',
            group_id=group_id,
            error=f'Duplicate group {group_id} not found',
        )
    return DuplicateGroupDetailResponse(
        status='success',
        group_id=group_id,
        member_count=len(members),
        members=[
            DuplicateGroupMember(
                image_id=m.image_id,
                image_path=m.image_path,
                is_primary=m.is_primary,
                duplicate_score=m.duplicate_score,
                width=m.width,
                height=m.height,
                indexed_at=m.indexed_at,
            )
            for m in members
        ],
    )
