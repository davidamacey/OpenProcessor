"""Reads of the culling suggestions: the photos a person has not marked, found through the signals.

Every read of a person's view takes the conjuncts ``query.build`` made over ``photo_state s`` as
``where`` with their ``params``. Statements, with the index each one reads:

- ``blurry_page``: ``ix_photo_signals_blur (project_id, sharpness) WHERE sharpness IS NOT NULL`` for the
  photos below the limit, worst first, each probed in ``photo_state`` by its primary key.
- ``free_in_view``, ``signals_of``, ``focus_grids_of``: primary keys of ``photo_state``, ``photo_signals`` and
  ``photo_focus_grids``.
- ``groups_of_members``: ``pk_near_dup_members`` (run, purpose, member).
- ``members_of_groups``: ``ix_near_dup_members_group`` joined to ``photo_state`` by its primary key.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

from sqlalchemy import text

from src.domain.focus_grid import FocusGrid


if TYPE_CHECKING:
    import uuid
    from collections.abc import Mapping, Sequence

    from sqlalchemy.ext.asyncio import AsyncSession

PAGE_CAP = 500


@dataclass(frozen=True)
class Blurry:
    photo_key: int
    sharpness: float


@dataclass(frozen=True)
class Signals:
    sharpness: float | None
    exposure: float | None


def _view(where: Sequence[str]) -> str:
    return ''.join(f' AND {w}' for w in where)


async def blurry_page(
    session: AsyncSession,
    project: uuid.UUID,
    blur_max: float,
    after: tuple[float, int] | None,
    where: Sequence[str],
    params: Mapping[str, Any],
    limit: int,
) -> list[Blurry]:
    """Up to ``limit`` unmarked photos in view below ``blur_max``, sharpest last, after ``after`` (the
    last row's sharpness and key)."""
    keyset = ''
    bound: dict[str, Any] = {
        **params,
        'cul_project': project,
        'cul_blur': blur_max,
        'cul_lim': min(limit, PAGE_CAP),
    }
    if after is not None:
        keyset = ' AND (sg.sharpness, sg.photo_key) > (CAST(:cul_s AS real), :cul_k)'
        bound |= {'cul_s': after[0], 'cul_k': after[1]}
    sql = (
        'SELECT sg.photo_key, sg.sharpness FROM photo_signals sg '  # nosec B608  constant fragments; values are bound
        'JOIN photo_state s ON s.photo_key = sg.photo_key '
        'WHERE sg.project_id = :cul_project AND sg.sharpness IS NOT NULL '
        f"AND sg.sharpness < CAST(:cul_blur AS real){keyset} AND s.pick = 'none' "
        f"AND s.media_kind = 'photo'{_view(where)} "
        'ORDER BY sg.sharpness, sg.photo_key LIMIT :cul_lim'
    )
    found = await session.execute(text(sql), bound)
    return [Blurry(int(r.photo_key), float(r.sharpness)) for r in found]


async def free_in_view(
    session: AsyncSession,
    photo_keys: Sequence[int],
    where: Sequence[str],
    params: Mapping[str, Any],
) -> set[int]:
    """The photos among ``photo_keys`` that carry no pick mark and that ``where`` keeps."""
    if not photo_keys:
        return set()
    sql = (
        'SELECT s.photo_key FROM photo_state s '  # nosec B608  constant fragments; values are bound
        f"WHERE s.photo_key = ANY(:cul_keys) AND s.pick = 'none'{_view(where)}"
    )
    found = await session.execute(text(sql), {**params, 'cul_keys': list(photo_keys)})
    return {int(r.photo_key) for r in found}


async def signals_of(session: AsyncSession, photo_keys: Sequence[int]) -> dict[int, Signals]:
    """Whole-photo sharpness and exposure of the photos that have them."""
    if not photo_keys:
        return {}
    found = await session.execute(
        text(
            'SELECT photo_key, sharpness, exposure FROM photo_signals '
            'WHERE photo_key = ANY(:cul_keys)'
        ),
        {'cul_keys': list(photo_keys)},
    )
    return {
        int(r.photo_key): Signals(
            None if r.sharpness is None else float(r.sharpness),
            None if r.exposure is None else float(r.exposure),
        )
        for r in found
    }


async def focus_grids_of(session: AsyncSession, photo_keys: Sequence[int]) -> dict[int, FocusGrid]:
    """The focus grid of each photo that has one (a photo stored before the grid, or a workspace's, has none)."""
    if not photo_keys:
        return {}
    found = await session.execute(
        text(
            'SELECT photo_key, cols, rows, grid FROM photo_focus_grids '
            'WHERE photo_key = ANY(:cul_keys)'
        ),
        {'cul_keys': list(photo_keys)},
    )
    return {int(r.photo_key): FocusGrid(int(r.cols), int(r.rows), bytes(r.grid)) for r in found}


async def groups_of_members(
    session: AsyncSession, run_id: uuid.UUID, photo_keys: Sequence[int]
) -> dict[int, uuid.UUID]:
    """The dedup group of the run that holds each photo that is in one."""
    if not photo_keys:
        return {}
    found = await session.execute(
        text(
            'SELECT member_id, group_id FROM near_dup_members WHERE run_id = :run '
            "AND purpose = 'dedup' AND member_id = ANY(:cul_keys)"
        ),
        {'run': run_id, 'cul_keys': list(photo_keys)},
    )
    return {int(r.member_id): r.group_id for r in found}


async def members_of_groups(
    session: AsyncSession,
    group_ids: Sequence[uuid.UUID],
    where: Sequence[str],
    params: Mapping[str, Any],
) -> list[tuple[uuid.UUID, int, bool]]:
    """``(group, photo, unmarked)`` for the members in view of each group, by group then photo."""
    if not group_ids:
        return []
    sql = (
        "SELECT nm.group_id, nm.member_id, s.pick = 'none' AS free FROM near_dup_members nm "  # nosec B608  constant fragments; values are bound
        'JOIN photo_state s ON s.photo_key = nm.member_id '
        f'WHERE nm.group_id = ANY(:cul_groups){_view(where)} ORDER BY nm.group_id, nm.member_id'
    )
    found = await session.execute(text(sql), {**params, 'cul_groups': list(group_ids)})
    return [(r.group_id, int(r.member_id), bool(r.free)) for r in found]


__all__ = [
    'Blurry',
    'Signals',
    'blurry_page',
    'free_in_view',
    'groups_of_members',
    'members_of_groups',
    'signals_of',
]
