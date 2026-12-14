"""Plans of lane L-P3's reads (pending the wave run: needs PostgreSQL 18 and 100,000 photos).

Every statement is the one the code sends: the already-present-by-content lookup of the target
(``uq_photos_sha256``), the selection read by photo keys (the primary key) and the items of the
selected photos (``ix_items_photo_key``, ``ix_item_state_photo_rank``). The library is
``_library_organise_seed`` (100,000 photos beside a neighbour's 200,000), the planner keeps its
defaults (ruling 8). The rule: no plan holds a sequential scan of ``photos`` or ``items``.
"""

from __future__ import annotations

import uuid
from collections.abc import Callable
from typing import Any

import _library_organise_seed as seed
import psycopg
import pytest
from _site_plan import plan_of
from fixtures.seed_cache import Seed, seed_handle
from test_library_organise_plans import _sqlalchemy

from src.db.repos import combine_reads, photos


pytestmark = pytest.mark.db

SHAS = [bytes([i % 256]) * 32 for i in range(200)]


def _held_by_content(project: Any, keys: list[int]) -> tuple[str, dict[str, Any]]:
    return _sqlalchemy(photos.photos_by_sha256_statement(project, SHAS))


def _selected_photos(project: Any, keys: list[int]) -> tuple[str, dict[str, Any]]:
    return _sqlalchemy(combine_reads.source_photos_of_keys_statement(project, keys))


def _items(project: Any, keys: list[int]) -> tuple[str, dict[str, Any]]:
    return _sqlalchemy(combine_reads.items_of_photos_statement(project, keys))


def _item_states(project: Any, keys: list[int]) -> tuple[str, dict[str, Any]]:
    return _sqlalchemy(combine_reads.item_states_of_photos_statement(project, keys))


# (case, index the plan must use (``a|b``: either), statement of the bound project)
CASES: tuple[tuple[str, str, Callable[[Any, list[int]], tuple[str, dict[str, Any]]]], ...] = (
    ('already present by content', 'uq_photos_sha256', _held_by_content),
    ('selected photos by key', 'photos_pkey|pk_photos', _selected_photos),
    ('items of the selected photos', 'ix_items_photo_key', _items),
    ('item states of the selected photos', 'ix_item_state_photo_rank', _item_states),
)  # fmt: skip


def _seed(conn: psycopg.Connection) -> dict[str, str]:
    return {'project': str(seed.seed_library_organise(conn))}


PG_SEED = Seed(
    _seed,
    defer_foreign_keys=(
        'photos', 'items', 'item_state', 'photo_state', 'entities', 'entity_state',
        'membership_state', 'faces',
    ),
)  # fmt: skip


@pytest.fixture(scope='module')
def planner(pg):
    """``(connection, project, photo keys)`` of the library of 100,000 photos."""
    project = uuid.UUID(seed_handle(pg, PG_SEED)['project'])
    with psycopg.connect(
        pg.conninfo('super'), autocommit=True, cursor_factory=psycopg.ClientCursor
    ) as conn:
        keys = [
            r[0]
            for r in conn.execute(
                'SELECT photo_key FROM photos WHERE project_id = %s ORDER BY photo_key LIMIT 2000',
                (project,),
            )
        ]
        yield conn, project, keys


@pytest.mark.parametrize(('case', 'index', 'make'), CASES, ids=[c[0] for c in CASES])
def test_each_read_of_a_send_uses_its_index_and_never_scans_the_big_tables(
    planner, case: str, index: str, make: Any
) -> None:
    conn, project, keys = planner
    sql, params = make(project, keys)
    plan = plan_of(conn, sql, params)
    assert any(name in plan for name in index.split('|')), f'{case}: {index} is not used:\n{plan}'
    assert 'Seq Scan on photos' not in plan, plan
    assert 'Seq Scan on items' not in plan, plan
    assert 'Seq Scan on item_state' not in plan, plan
