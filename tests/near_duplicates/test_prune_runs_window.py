"""``near_dup.prune_runs_statement`` keeps the newest ``keep_superseded`` finished runs of a level and deletes
the rest by a ``row_number()`` window, not ``OFFSET``: the same rows go as under the old statement.

Run on an in-memory SQLite table of the columns the statement reads (SQLite 3.25+ has window functions); the
PostgreSQL text of the statement is checked for the window and for the absence of ``OFFSET``."""

from __future__ import annotations

import datetime as dt
import uuid

import pytest
from sqlalchemy import create_engine, text
from sqlalchemy.dialects import postgresql

from src.db.repos.near_dup import prune_runs_statement


PROJECT = uuid.UUID(int=1)
OTHER = uuid.UUID(int=2)
T0 = dt.datetime(2026, 12, 1, tzinfo=dt.UTC)


def _table():
    engine = create_engine('sqlite://')
    with engine.begin() as conn:
        conn.execute(
            text(
                'CREATE TABLE near_dup_runs (id CHAR(32) PRIMARY KEY, project_id CHAR(32), level TEXT, '
                'status TEXT, started_at TIMESTAMP)'
            )
        )
    return engine


def _insert(engine, rows) -> None:
    with engine.begin() as conn:
        for n, project, level, status, minutes in rows:
            conn.execute(
                text('INSERT INTO near_dup_runs VALUES (:id, :p, :l, :s, :t)'),
                {
                    'id': uuid.UUID(int=n).hex,
                    'p': project.hex,
                    'l': level,
                    's': status,
                    't': (T0 + dt.timedelta(minutes=minutes)).isoformat(sep=' '),
                },
            )


def _left(engine) -> set[int]:
    with engine.connect() as conn:
        return {uuid.UUID(r[0]).int for r in conn.execute(text('SELECT id FROM near_dup_runs'))}


@pytest.mark.parametrize('keep', [0, 1, 2, 5, 9])
def test_the_newest_runs_stay_and_the_others_of_that_level_and_project_go(keep: int) -> None:
    engine = _table()
    # runs 1..6 superseded or failed, oldest first; run 7 current; runs 8, 9 are other level / project
    mine = [(n, PROJECT, 'item', 'superseded' if n % 2 else 'failed', n) for n in range(1, 7)]
    _insert(
        engine,
        [
            *mine,
            (7, PROJECT, 'item', 'current', 7),
            (8, PROJECT, 'image', 'superseded', 1),
            (9, OTHER, 'item', 'superseded', 1),
        ],
    )
    with engine.begin() as conn:
        conn.execute(prune_runs_statement(PROJECT, 'item', keep))
    newest = {n for n, *_ in sorted(mine, key=lambda r: -r[4])[:keep]}
    assert _left(engine) == {*newest, 7, 8, 9}


def test_runs_that_started_at_the_same_time_are_cut_in_the_same_order_every_time() -> None:
    engine = _table()
    _insert(engine, [(n, PROJECT, 'item', 'superseded', 1) for n in range(1, 5)])
    with engine.begin() as conn:
        conn.execute(prune_runs_statement(PROJECT, 'item', 2))
    assert _left(engine) == {4, 3}  # the id breaks the tie, newest id kept


def test_the_statement_ranks_by_a_window_and_has_no_offset() -> None:
    sql = str(
        prune_runs_statement(PROJECT, 'item', 3).compile(dialect=postgresql.dialect())
    ).upper()
    assert 'ROW_NUMBER() OVER' in sql
    assert 'OFFSET' not in sql
