"""``records.prune_group_statement`` keeps the newest ``keep`` operations of a retention group and deletes the
rest by a ``row_number()`` window, not ``OFFSET``: the same rows go as under the old statement, and an
operation still writing or undoing is never deleted though it counts toward the ``keep``.

Run on an in-memory SQLite table of the columns the statement reads (SQLite 3.25+ has window functions); the
PostgreSQL text of the statement is checked for the window and for the absence of ``OFFSET``."""

from __future__ import annotations

import uuid

import pytest
from sqlalchemy import create_engine, text
from sqlalchemy.dialects import postgresql

from src.db.models.datasets import LabelOperation
from src.db.repos.records import prune_group_statement


PROJECT = uuid.UUID(int=1)
OTHER = uuid.UUID(int=2)


def _engine(rows: list[tuple[int, uuid.UUID, str, str]]):
    engine = create_engine('sqlite://')
    with engine.begin() as conn:
        conn.execute(
            text(
                'CREATE TABLE label_operations (id CHAR(32) PRIMARY KEY, project_id CHAR(32), '
                'kind TEXT, status TEXT)'
            )
        )
        for n, project, kind, status in rows:
            conn.execute(
                text('INSERT INTO label_operations VALUES (:id, :p, :k, :s)'),
                {'id': uuid.UUID(int=n).hex, 'p': project.hex, 'k': kind, 's': status},
            )
    return engine


def _left(engine) -> set[int]:
    with engine.connect() as conn:
        return {uuid.UUID(r[0]).int for r in conn.execute(text('SELECT id FROM label_operations'))}


@pytest.mark.parametrize('keep', [0, 1, 3, 6, 20])
def test_the_newest_of_the_group_stay_and_the_older_of_the_group_go(keep: int) -> None:
    ids = range(1, 11)  # a group of ten, oldest first
    rows = [(n, PROJECT, 'bulk', 'applied') for n in ids]
    rows += [(20, PROJECT, 'single', 'applied'), (21, OTHER, 'bulk', 'applied')]
    engine = _engine(rows)
    group = LabelOperation.kind == 'bulk'
    with engine.begin() as conn:
        conn.execute(prune_group_statement(PROJECT, keep=keep, group=group))
    assert _left(engine) == {*sorted(ids, reverse=True)[:keep], 20, 21}


def test_an_operation_still_writing_is_never_deleted_and_still_counts_toward_the_keep() -> None:
    rows = [
        (1, PROJECT, 'bulk', 'applied'),
        (2, PROJECT, 'bulk', 'writing'),
        (3, PROJECT, 'bulk', 'undoing'),
        (4, PROJECT, 'bulk', 'applied'),
        (5, PROJECT, 'bulk', 'applied'),
    ]
    engine = _engine(rows)
    with engine.begin() as conn:
        conn.execute(prune_group_statement(PROJECT, keep=2, group=LabelOperation.kind == 'bulk'))
    # ranks by id newest first: 5, 4 stay; 3 (undoing) and 2 (writing) are past the keep but spared; 1 goes
    assert _left(engine) == {2, 3, 4, 5}


def test_the_statement_ranks_by_a_window_and_has_no_offset() -> None:
    sql = str(
        prune_group_statement(PROJECT, keep=3, group=LabelOperation.kind == 'bulk').compile(
            dialect=postgresql.dialect()
        )
    ).upper()
    assert 'ROW_NUMBER() OVER' in sql
    assert 'OFFSET' not in sql
