"""The stacks and signals the stack and culling database tests share, written onto the eight-photo
``world`` of ``_exclusion_worlds``. Every test imports them from here, never from another test module."""

from __future__ import annotations

import uuid
from contextlib import asynccontextmanager
from typing import TYPE_CHECKING, Any

import psycopg
from _exclusion_worlds import _analyser, _sql
from _research_seed import make_profile

from src.config.project_context import bind_project
from src.services.projects.records import record_from_row
from src.services.projects.store import get_row


if TYPE_CHECKING:
    from collections.abc import AsyncIterator, Mapping

GROUP_A, GROUP_B = (0, 1, 2), (3, 4, 5)
"""Positions in ``world['keys']``: A holds Ana's two photos and one more, B three others."""


@asynccontextmanager
async def bound_project(world: dict[str, Any]) -> AsyncIterator[None]:
    """The world's project bound as a route binds it: the config store reads the bound project, never
    a ``project`` argument."""
    ((slug,),) = _sql(world['pg'], 'SELECT slug FROM projects WHERE id = %s', world['project'])
    with bind_project(record_from_row(await get_row(slug))):
        yield


def seed_run(world: dict[str, Any], groups: list[tuple[int, ...]]) -> list[uuid.UUID]:
    """A current image run holding ``groups`` (positions in ``world['keys']``); their lineage ids."""
    pg, project, keys = world['pg'], world['project'], world['keys']
    lineages = []
    with psycopg.connect(pg.conninfo('super'), autocommit=True) as conn:
        profile = make_profile(conn, project, 'near_dup_profile')
        made = conn.execute(
            'INSERT INTO near_dup_runs (project_id, level, mode, status, params, space, '
            "algorithm_version, profile_config_id, profile_revision, finished_at) VALUES (%s, 'image', "
            "'full', 'current', '{}'::jsonb, 'frame', 'v1', %s, %s, now()) RETURNING id",
            (project, *profile),
        ).fetchone()
        assert made is not None
        run = made[0]
        for members in groups:
            lineage = uuid.uuid4()
            lineages.append(lineage)
            row = conn.execute(
                'INSERT INTO near_dup_groups (run_id, purpose, lineage_id, representative_id, '
                "member_count, min_edge_cosine, min_cosine_to_rep) VALUES (%s, 'dedup', %s, %s, %s, "
                '0.97, 0.97) RETURNING id',
                (run, lineage, keys[members[0]], len(members)),
            ).fetchone()
            assert row is not None
            group = row[0]
            for m in members:
                conn.execute(
                    'INSERT INTO near_dup_members (run_id, purpose, member_id, group_id, '
                    "is_representative, cosine_to_rep) VALUES (%s, 'dedup', %s, %s, %s, 0.97)",
                    (run, keys[m], group, m == members[0]),
                )
    return lineages


def set_signals(
    world: dict[str, Any],
    sharpness: Mapping[int, float],
    exposure: Mapping[int, float] | None = None,
) -> None:
    """Whole-photo sharpness (and exposure) of the photos at these positions."""
    analyser = _analyser(world['pg'], 'signals')
    for position, value in sharpness.items():
        _sql(
            world['pg'],
            'INSERT INTO photo_signals (photo_key, project_id, analyser_id, sharpness, exposure) '
            'VALUES (%s, %s, %s, %s, %s)',
            world['keys'][position], world['project'], analyser, value,
            (exposure or {}).get(position),
        )  # fmt: skip
