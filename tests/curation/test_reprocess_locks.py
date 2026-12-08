"""The re-run lock rule as SQL (``rerun_locks``) and as Python (``fold_locks``) select the same items.

Both run over one table of random folded rows on SQLite (``strpos`` is mapped to ``instr``): the
check is of the predicates' logic, not of the planner (the plans are ``tests/db/test_rerun_plans.py``).
"""

from __future__ import annotations

import random
import sqlite3
from typing import Any

import pytest

from src.config.region_rejection import REJECT_REASON_HUMAN
from src.config.region_source import CANDIDATE_IMPORT
from src.db.queries import rerun_locks
from src.domain import fold_locks
from src.domain.ingest_class_sources import LABEL_IMPORT_CLASS_SOURCE


SOURCES = ['human', 'human_move', 'vlm', 'detector', LABEL_IMPORT_CLASS_SOURCE, None]
BOX_SOURCES = ['human', CANDIDATE_IMPORT, 'detector', None]
STATES = ['accepted', 'proposed', 'rejected']


def _boxes(rng: random.Random) -> list[dict[str, Any]]:
    return [
        {
            'source': rng.choice(BOX_SOURCES),
            'rejection_reason': rng.choice([None, REJECT_REASON_HUMAN, 'verifier']),
            'text_source': rng.choice([None, 'human', 'reader']),
            'state': rng.choice(STATES),
        }
        for _ in range(rng.choice([0, 0, 1, 2]))
    ]


def _rows(rng: random.Random, n: int) -> list[dict[str, Any]]:
    return [
        {
            'item_key': k,
            'class_source': rng.choice(SOURCES),
            'class_validated': rng.random() < 0.4,
            'holdout': rng.random() < 0.1,
            'geometry_source': rng.choice(['detector', 'human', 'import']),
            'import_ids': rng.choice([[], ['i']]),
            'region_validated': rng.random() < 0.4,
            'region_verifier': rng.choice(['human', 'import', 'vlm', None]),
            'boxes': _boxes(rng),
        }
        for k in range(1, n + 1)
    ]


def _python(row: dict[str, Any]) -> dict[str, bool]:
    klass = fold_locks.is_locked_class(
        class_source=row['class_source'],
        class_validated=row['class_validated'],
        holdout=row['holdout'],
    )
    geometry = fold_locks.is_locked_geometry(
        human_geometry=row['geometry_source'] == 'human',
        import_geometry=fold_locks.has_import_geometry(
            import_ids=row['import_ids'],
            class_source=row['class_source'],
            class_validated=row['class_validated'],
        ),
        holdout=row['holdout'],
    )
    box = any(fold_locks.box_is_locked(**b) for b in row['boxes'])
    return {
        'class': klass,
        'geometry_or_class': geometry,
        'box': box,
        'region': bool(row['region_validated']) and row['region_verifier'] in ('human', 'import'),
        'item': fold_locks.is_locked_item(
            class_locked=klass,
            geometry_locked=geometry,
            any_box_locked=box,
            region_validated=bool(row['region_validated']),
            region_verifier=row['region_verifier'],
        ),
    }


@pytest.fixture
def world() -> tuple[sqlite3.Connection, list[dict[str, Any]]]:
    rows = _rows(random.Random(5), 600)
    db = sqlite3.connect(':memory:')
    db.execute(
        'CREATE TABLE item_state (item_key, class_source, class_validated, holdout, '
        'geometry_source, region_validated, region_verifier)'
    )
    db.execute('CREATE TABLE box_state (item_key, source, rejection_reason, text_source, state)')
    for r in rows:
        db.execute(
            'INSERT INTO item_state VALUES (?, ?, ?, ?, ?, ?, ?)',
            [r[c] for c in ('item_key', 'class_source', 'class_validated', 'holdout',
                            'geometry_source', 'region_validated', 'region_verifier')],
        )  # fmt: skip
        db.executemany(
            'INSERT INTO box_state VALUES (?, ?, ?, ?, ?)',
            [(r['item_key'], b['source'], b['rejection_reason'], b['text_source'], b['state'])
             for b in r['boxes']],
        )  # fmt: skip
    return db, rows


def _chosen(db: sqlite3.Connection, predicate: str) -> set[int]:
    sql = predicate.replace('strpos(', 'instr(')
    return {r[0] for r in db.execute(f'SELECT s.item_key FROM item_state s WHERE {sql}')}


@pytest.mark.parametrize(
    ('predicate', 'key'),
    [
        (rerun_locks.CLASS_LOCKED, 'class'),
        (rerun_locks.BOX_LOCKED, 'box'),
        (rerun_locks.REGION_SET_LOCKED, 'region'),
        (rerun_locks.ITEM_LOCKED, 'item'),
    ],
)
def test_the_sql_and_the_python_rule_select_the_same_items(
    world: tuple[sqlite3.Connection, list[dict[str, Any]]], predicate: str, key: str
) -> None:
    db, rows = world
    expected = {r['item_key'] for r in rows if _python(r)[key]}
    assert _chosen(db, predicate) == expected
    assert 0 < len(expected) < len(rows), 'the sample holds locked and open items'


def test_the_human_geometry_fragment_is_the_human_part_of_the_geometry_lock(
    world: tuple[sqlite3.Connection, list[dict[str, Any]]],
) -> None:
    db, rows = world
    human = {r['item_key'] for r in rows if r['geometry_source'] == 'human'}
    assert _chosen(db, rerun_locks.GEOMETRY_LOCKED) == human
    # the import and holdout parts of the geometry lock are inside the class lock
    geometry = {r['item_key'] for r in rows if _python(r)['geometry_or_class']}
    assert geometry <= human | _chosen(db, rerun_locks.CLASS_LOCKED)


def test_not_of_a_fragment_is_never_null(
    world: tuple[sqlite3.Connection, list[dict[str, Any]]],
) -> None:
    db, rows = world
    open_items = _chosen(db, f'NOT {rerun_locks.ITEM_LOCKED}')
    assert open_items == {r['item_key'] for r in rows if not _python(r)['item']}
