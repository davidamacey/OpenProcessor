"""What the two bulk label operations count and select, on the record (lane S9e-ii; needs PostgreSQL).

Each statement is read as the app role inside ``project_tx``: the project predicate and row security both
keep another project's rows out. The selections are also held to the rules of their builders by the
offline parity test (``tests/domain/test_label_op_where_sql_python.py``); here the same predicates run in
PostgreSQL over the seeded rows. Run by the wave.
"""

from __future__ import annotations

import asyncio
import uuid
from typing import TYPE_CHECKING, Any

import psycopg
import pytest
from _item_read_support import new_project as new_project_row, seed_items
from _storage_seed import analyser

from src.db.queries.label_op_where import accept_bar, accept_where, adoptable_where
from src.db.repos.label_op_reads import accept_held_back, adoptable_by_name, detector_names
from src.db.repos.selection_reads import selection_crop_ids
from src.db.session import async_session_factory, project_tx


if TYPE_CHECKING:
    from collections.abc import Awaitable, Callable

    from _vector_world import World
    from fixtures.postgres import PgDatabase

pytest_plugins = ['_vector_world']
pytestmark = [pytest.mark.db, pytest.mark.usefixtures('bound_async_engine')]

DETECTOR = 'detector'
SOURCES = [DETECTOR]


def _read(project: uuid.UUID, fn: Callable[[Any], Awaitable[Any]]) -> Any:
    async def run() -> Any:
        async with async_session_factory()() as session, project_tx(session, project):
            return await fn(session)

    return asyncio.run(run())


def _keys(conn: psycopg.Connection[Any], project: uuid.UUID, n: int) -> list[int]:
    return [
        r[0]
        for r in conn.execute(
            'SELECT item_key FROM item_state WHERE project_id = %s ORDER BY item_key LIMIT %s',
            (project, n),
        )
    ]


def _set(conn: psycopg.Connection[Any], key: int, **columns: Any) -> None:
    names = ', '.join(f'{c} = %s' for c in columns)
    conn.execute(f'UPDATE item_state SET {names} WHERE item_key = %s', (*columns.values(), key))


def _reset(conn: psycopg.Connection[Any], project: uuid.UUID) -> None:
    conn.execute(
        'UPDATE item_state SET class_id = NULL, class_source = NULL, class_confidence = NULL, '
        'class_validated = false, excluded = false, holdout = false, audit_sample = false, '
        'review_dismissed_at = NULL, detector_class_name = NULL WHERE project_id = %s',
        (project,),
    )


def _detections(
    conn: psycopg.Connection[Any], project: uuid.UUID, keys: list[int], names: list[str], det: int
) -> None:
    for key, name in zip(keys, names, strict=True):
        conn.execute(
            'INSERT INTO detections (project_id, photo_key, item_key, analyser_id, bbox, class_name) '
            "SELECT project_id, photo_key, item_key, %s, '{0,0,1,1}', %s FROM items "
            'WHERE item_key = %s AND project_id = %s',
            (det, name, key, project),
        )


def test_the_census_names_the_detectors_labels_of_this_project_only(
    pg: PgDatabase, scratch_world: World
) -> None:
    project = scratch_world.project
    with psycopg.connect(pg.conninfo('super'), autocommit=True) as conn:
        other = new_project_row(conn)
        seed_items(conn, other, 50)
        keys = _keys(conn, project, 5)
        theirs = _keys(conn, other, 1)
        detector = analyser(conn, 'detector', 'census-a')
        second = analyser(conn, 'detector', 'census-b')
        vocab = analyser(conn, 'open_vocab', 'census-v')
        _detections(conn, project, keys[:3], ['car', 'car', 'bus'], detector)
        _detections(conn, project, keys[3:4], ['zebra'], second)
        _detections(conn, project, keys[4:5], ['okapi'], vocab)  # not a detector's label
        _detections(conn, other, theirs, ['giraffe'], detector)
    assert _read(project, lambda s: detector_names(s, project, limit=100)) == [
        'bus',
        'car',
        'zebra',
    ]
    assert _read(other, lambda s: detector_names(s, other, limit=100)) == ['giraffe']
    assert _read(project, lambda s: detector_names(s, project, limit=2)) == ['bus', 'car']


def test_the_adoptable_counts_leave_out_what_the_lock_rule_protects(
    pg: PgDatabase, scratch_world: World
) -> None:
    project = scratch_world.project
    with psycopg.connect(pg.conninfo('super'), autocommit=True) as conn:
        other = new_project_row(conn)
        seed_items(conn, other, 30)
        _reset(conn, project)
        keys = _keys(conn, project, 9)
        for key, name in zip(
            keys, ['car', 'car', 'car', 'bus', 'car', 'car', 'car', 'car'], strict=False
        ):
            _set(conn, key, detector_class_name=name)
        _set(conn, keys[2], class_id=1)  # already classed
        _set(conn, keys[4], class_validated=True)
        _set(conn, keys[5], excluded=True)
        _set(conn, keys[6], holdout=True)
        # keys[7] is adoptable; keys[8] carries no detector label
        conn.execute(
            "UPDATE item_state SET detector_class_name = 'car' WHERE project_id = %s", (other,)
        )
    assert _read(project, lambda s: adoptable_by_name(s, project, limit=100)) == {
        'car': 3,
        'bus': 1,
    }
    adoptable = _read(
        project,
        lambda s: selection_crop_ids(s, project, adoptable_where(['bus']), limit=10),
    )
    assert len(adoptable) == 1
    both = _read(
        project,
        lambda s: selection_crop_ids(s, project, adoptable_where(['car', 'bus']), limit=10),
    )
    assert len(both) == 4
    assert (
        len(
            _read(
                project, lambda s: selection_crop_ids(s, project, adoptable_where(['x']), limit=10)
            )
        )
        == 0
    )
    assert _read(project, lambda s: adoptable_by_name(s, project, limit=1)) == {'car': 3}


def test_the_held_back_counts_report_the_first_protection_of_each_item_once(
    pg: PgDatabase, scratch_world: World
) -> None:
    project = scratch_world.project
    with psycopg.connect(pg.conninfo('super'), autocommit=True) as conn:
        other = new_project_row(conn)
        seed_items(conn, other, 30)
        conn.execute(
            "UPDATE item_state SET class_id = 1, class_source = 'detector', class_confidence = 0.99, "
            'excluded = true WHERE project_id = %s',
            (other,),
        )
        _reset(conn, project)
        keys = _keys(conn, project, 14)
        for key in keys:
            _set(conn, key, class_id=1, class_source=DETECTOR, class_confidence=0.99)
        _set(conn, keys[0], excluded=True)
        _set(conn, keys[1], review_dismissed_at='2026-11-01')
        _set(conn, keys[2], excluded=True, holdout=True, audit_sample=True, class_validated=True)
        _set(conn, keys[3], holdout=True)
        _set(conn, keys[4], holdout=True, audit_sample=True, class_validated=True)
        _set(conn, keys[5], audit_sample=True)
        _set(conn, keys[6], audit_sample=True, class_validated=True)
        _set(conn, keys[7], class_validated=True)
        _set(conn, keys[8], class_confidence=0.4)  # below the bar: not counted at all
        _set(conn, keys[9], class_source='human')  # not a machine label
        _set(conn, keys[10], class_id=None)
        # keys[11..13] are writable
    bar = accept_bar(0.95, SOURCES)
    held = _read(project, lambda s: accept_held_back(s, project, bar))
    # three excluded or dismissed (one of them also held out, sampled and validated), two held out,
    # two in the audit sample, one validated
    assert tuple(held) == (3, 2, 2, 1)
    writable = _read(
        project,
        lambda s: selection_crop_ids(s, project, accept_where(0.95, SOURCES), limit=100),
    )
    assert len(writable) == 3
    other_held = _read(other, lambda s: accept_held_back(s, other, bar))
    assert tuple(other_held) == (30, 0, 0, 0)
    assert tuple(
        _read(project, lambda s: accept_held_back(s, project, accept_bar(0.995, SOURCES)))
    ) == (0, 0, 0, 0)
