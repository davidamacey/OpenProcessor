"""The region evaluator's reads on a real database (pending the wave run).

A project of 200,000 photos with one item each (``seed_items``). The first photos get a region
status, and some of them a box. The tests read the cohort back through :class:`DbRegionSource` (a
frame by its id and by its path, a name the project does not hold), count the statements it runs
(the same for a cohort of a few frames and of hundreds: there is no read per frame) and read the
plans of the two set reads at that size with no planner option set.
"""

from __future__ import annotations

import uuid
from typing import TYPE_CHECKING, Any

import psycopg
import pytest
from _app_plan import app_explain
from _item_read_support import new_project, seed_items
from fixtures.seed_cache import Seed, seed_handle
from sqlalchemy import event
from sqlalchemy.dialects import postgresql

from src.db.engine import current_async_engine
from src.db.repos.region_eval_reads import frames_statement, item_keys_statement
from src.db.session import async_session_factory
from src.domain.wire_ids import to_wire
from src.services.curation.region_eval_data import CohortImage, DbRegionSource


if TYPE_CHECKING:
    from collections.abc import Iterator

pytestmark = [pytest.mark.db, pytest.mark.usefixtures('bound_async_engine')]

PHOTOS = 200_000
BOXED = 400
"""Items ``1..BOXED`` (by key) hold an accepted box; the next 100 are ``no_region_visible``."""


def _seed(conn: psycopg.Connection) -> dict[str, str]:
    project = new_project(conn)
    seed_items(conn, project, PHOTOS)
    conn.execute(
        'WITH ranked AS (SELECT item_key, row_number() OVER (ORDER BY item_key) n '
        'FROM item_state WHERE project_id = %s) '
        "UPDATE item_state s SET region_status = CASE WHEN r.n <= %s THEN 'detected' "
        "ELSE 'no_region_visible' END FROM ranked r WHERE s.item_key = r.item_key AND r.n <= %s",
        (project, BOXED, BOXED + 100),
    )
    conn.execute(
        'INSERT INTO box_state (project_id, item_key, box_id, bbox, state, ordinal) '
        "SELECT project_id, item_key, 'b1', '{0.1,0.1,0.5,0.5}', 'accepted', 0 "
        "FROM item_state WHERE project_id = %s AND region_status = 'detected'",
        (project,),
    )
    conn.execute('ANALYZE item_state')
    conn.execute('ANALYZE box_state')
    conn.execute('ANALYZE photos')
    return {'project': str(project)}


PG_SEED = Seed(
    _seed, defer_foreign_keys=('photos', 'items', 'item_state', 'sum_items', 'box_state')
)


@pytest.fixture(scope='module')
def world(pg: Any) -> tuple[Any, uuid.UUID]:
    return pg, uuid.UUID(seed_handle(pg, PG_SEED)['project'])


def _photos(pg: Any, project: uuid.UUID, limit: int) -> list[tuple[uuid.UUID, str]]:
    """The first ``limit`` photos in key order: ``(image_id, storage_key)``."""
    with psycopg.connect(pg.conninfo('super'), autocommit=True) as conn:
        return [
            (r[0], r[1])
            for r in conn.execute(
                'SELECT image_id, storage_key FROM photos WHERE project_id = %s '
                'ORDER BY photo_key LIMIT %s',
                (project, limit),
            )
        ]


def _plan(pg: Any, statement: Any) -> str:
    sql = statement.compile(dialect=postgresql.dialect(), compile_kwargs={'literal_binds': True})
    with psycopg.connect(pg.conninfo('super'), autocommit=True) as conn:
        conn.execute('ANALYZE photos')
        conn.execute('ANALYZE item_state')
        return '\n'.join(r[0] for r in app_explain(conn, f'EXPLAIN {sql}'))


class _Counter:
    def __init__(self) -> None:
        self.statements = 0

    def __call__(self, *_args: Any) -> None:
        self.statements += 1


@pytest.fixture
def counted() -> Iterator[_Counter]:
    counter = _Counter()
    engine = current_async_engine().sync_engine
    event.listen(engine, 'before_cursor_execute', counter)
    yield counter
    event.remove(engine, 'before_cursor_execute', counter)


async def _regions(project: uuid.UUID, cohort: list[CohortImage]) -> Any:
    async with async_session_factory()() as session:
        return await DbRegionSource(session, project).regions_for(cohort)


def _frame(image_id: str | None, path: str) -> CohortImage:
    return CohortImage(key=path, server_path=path, gt=[], image_id=image_id)


@pytest.mark.asyncio
async def test_a_frame_is_found_by_its_id_by_its_path_and_a_stranger_stays_unresolved(
    world: Any,
) -> None:
    pg, project = world
    photos = _photos(pg, project, BOXED + 100)
    by_id = _frame(to_wire(photos[0][0]), photos[0][1])
    by_path = _frame(None, photos[1][1])
    empty = _frame(None, photos[BOXED + 5][1])
    stranger = _frame(None, 'no/such/photo.jpg')

    regions = await _regions(project, [by_id, by_path, empty, stranger])

    assert by_path.image_id == to_wire(photos[1][0])
    assert empty.image_id == to_wire(photos[BOXED + 5][0])
    assert stranger.image_id is None
    (boxed,) = regions[to_wire(photos[0][0])]
    assert (boxed.status, boxed.box) == ('detected', pytest.approx((0.1, 0.1, 0.5, 0.5)))
    (none,) = regions[to_wire(photos[BOXED + 5][0])]
    assert (none.status, none.box) == ('no_region_visible', None)
    assert set(regions) == {to_wire(photos[i][0]) for i in (0, 1, BOXED + 5)}


@pytest.mark.asyncio
async def test_the_statements_do_not_grow_with_the_cohort(world: Any, counted: _Counter) -> None:
    pg, project = world
    photos = _photos(pg, project, 600)

    def cohort(n: int) -> list[CohortImage]:
        return [_frame(None, path) for _id, path in photos[:n]]

    await _regions(project, cohort(3))
    few = counted.statements
    counted.statements = 0
    await _regions(project, cohort(600))
    assert counted.statements == few


def test_the_frames_are_read_by_the_unique_keys_without_a_scan(world: Any) -> None:
    pg, project = world
    photos = _photos(pg, project, 500)
    plan = _plan(
        pg,
        frames_statement(project, [i for i, _p in photos[:250]], [p for _i, p in photos[250:]]),
    )
    assert 'Seq Scan on photos' not in plan, plan
    assert 'uq_photos_image_id' in plan, plan
    assert 'ix_photos_storage_key' in plan, plan


def test_the_items_of_the_frames_are_read_by_the_photo_index_without_a_scan(world: Any) -> None:
    pg, project = world
    with psycopg.connect(pg.conninfo('super'), autocommit=True) as conn:
        keys = [
            r[0]
            for r in conn.execute(
                'SELECT photo_key FROM photos WHERE project_id = %s ORDER BY photo_key LIMIT 500',
                (project,),
            )
        ]
    plan = _plan(pg, item_keys_statement(project, keys))
    assert 'Seq Scan on item_state' not in plan, plan
    assert 'ix_item_state_photo_rank' in plan, plan
