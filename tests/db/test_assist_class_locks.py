"""Which items an assist chunk and the explicit apply treat as class-locked (pending the wave run:
needs PostgreSQL 18).

A small project pins what ``split_by_class_lock`` picks. The lock is the class half of the item lock
(``selection_reads.CLASS_LOCKED``): a person's class, a validated import's class and a holdout item. A
person's box does not lock the class and an item with no class source is open. The statement is the
state's primary key in key order after one read of ``uq_items_crop_id`` (``tests/db/test_vlm_work_list_plans.py``
holds the plan of the same fragment).
"""

from __future__ import annotations

import uuid
from dataclasses import replace
from typing import TYPE_CHECKING, Any

import psycopg
import pytest
from _item_read_support import new_project as new_project_row, seed_items

from src.config.curation_accessors import base_curation_config
from src.config.project_context import bind_project
from src.config.projects import new_project_record
from src.domain.wire_ids import to_wire
from src.services.curation.assist.class_locks import split_by_class_lock


if TYPE_CHECKING:
    from collections.abc import Iterator

    from fixtures.postgres import PgDatabase

pytestmark = [pytest.mark.db, pytest.mark.usefixtures('bound_async_engine')]


@pytest.fixture
def small(pg: PgDatabase) -> Iterator[dict[str, str]]:
    """Wire ids of one item per case, in a project of its own."""
    with psycopg.connect(pg.conninfo('super'), autocommit=True) as conn:
        project = new_project_row(conn)
        seed_items(conn, project, 8)
        keys = [
            r[0]
            for r in conn.execute(
                'SELECT item_key FROM item_state WHERE project_id = %s ORDER BY item_key',
                (project,),
            )
        ]
        conn.execute(
            "UPDATE item_state SET class_source = 'item_proposal', class_validated = false, "
            'holdout = false WHERE project_id = %s',
            (project,),
        )
        cases = ('plain', 'person', 'import', 'held', 'kept_box', 'no_source', 'excluded', 'extra')
        by_case = dict(zip(cases, keys, strict=True))

        def state(case: str, **columns: Any) -> None:
            sets = ', '.join(f'{c} = %s' for c in columns)
            conn.execute(
                f'UPDATE item_state SET {sets} WHERE item_key = %s',
                (*columns.values(), by_case[case]),
            )

        state('person', class_source='human_move')
        state('import', class_source='external_label', class_validated=True)
        state('held', holdout=True)
        state('kept_box', geometry_source='human')
        state('no_source', class_source=None)
        state('excluded', excluded=True)
        wire = {
            r[0]: to_wire(r[1])
            for r in conn.execute(
                'SELECT item_key, crop_id FROM item_state WHERE project_id = %s', (project,)
            )
        }
        row = conn.execute('SELECT slug FROM projects WHERE id = %s', (project,)).fetchone()
        assert row is not None
        slug = row[0]
    record = replace(new_project_record(slug, base_curation_config()), id=project)
    with bind_project(record):
        yield {case: wire[key] for case, key in by_case.items()}


@pytest.mark.asyncio
async def test_a_persons_class_a_validated_import_and_the_holdout_are_locked(
    small: dict[str, str],
) -> None:
    ids = list(small.values())

    open_ids, locked = await split_by_class_lock(ids)

    assert locked == [small[c] for c in ('person', 'import', 'held')]
    # a person's box, a missing class source and an exclusion do not lock the class
    assert open_ids == [small[c] for c in ('plain', 'kept_box', 'no_source', 'excluded', 'extra')]


@pytest.mark.asyncio
async def test_an_id_with_no_item_is_in_neither_list_and_a_repeat_is_counted_once(
    small: dict[str, str],
) -> None:
    ghost = uuid.uuid4().hex

    open_ids, locked = await split_by_class_lock(
        [small['plain'], ghost, small['plain'], small['person']]
    )

    assert (open_ids, locked) == ([small['plain']], [small['person']])


@pytest.mark.asyncio
async def test_no_ids_read_nothing() -> None:
    assert await split_by_class_lock([]) == ([], [])
