"""The sweep's witness of other projects' rows notices a write to them, and only digests what was written.

Pending the wave run: needs PostgreSQL (the ``db`` tier)."""

from __future__ import annotations

import uuid
from typing import TYPE_CHECKING

import psycopg
import pytest

from curation.cross_project_leak._foreign_witness import ForeignWitness


if TYPE_CHECKING:
    from fixtures.postgres import PgDatabase

pytestmark = pytest.mark.db


def _project(conn: psycopg.Connection, slug: str) -> uuid.UUID:
    project = uuid.uuid4()
    conn.execute('INSERT INTO project_slugs (slug) VALUES (%s)', (slug,))
    conn.execute(
        'INSERT INTO projects (id, slug, display_name, status, storage_prefix, model_prefix, '
        "mlflow_experiment, created_by) VALUES (%s, %s, %s, 'active', %s, %s, %s, 'test')",
        (project, slug, slug, f'projects/{slug}', f'{slug}__', slug),
    )
    return project


def _job(conn: psycopg.Connection, project: uuid.UUID) -> uuid.UUID:
    row = conn.execute(
        'INSERT INTO jobs (project_id, kind, queue, status, max_queue_wait, requested_by) '
        "VALUES (%s, 'noop', 'jobs', 'queued', interval '1 hour', 'test') RETURNING id",
        (project,),
    ).fetchone()
    assert row is not None
    return row[0]


@pytest.fixture
def world(pg: PgDatabase) -> tuple[ForeignWitness, uuid.UUID, uuid.UUID, str]:
    suffix = uuid.uuid4().hex[:6]
    with psycopg.connect(pg.conninfo('super'), autocommit=True) as conn:
        asker = _project(conn, f'asker-{suffix}')
        other = _project(conn, f'other-{suffix}')
        _job(conn, asker)
        _job(conn, other)
    witness = ForeignWitness.open(pg.conninfo('super'), pg.conninfo('app'), f'asker-{suffix}')
    return witness, asker, other, pg.conninfo('super')


def test_a_write_that_changes_no_row_of_another_project_is_no_leak(
    world: tuple[ForeignWitness, uuid.UUID, uuid.UUID, str],
) -> None:
    witness, asker, _other, conninfo = world
    witness.settle()
    with psycopg.connect(conninfo, autocommit=True) as conn:
        _job(conn, asker)
    leaks, asker_changed = witness.after_write('route')
    assert leaks == []
    assert asker_changed
    assert witness.table_comparisons == len(witness.others), 'only the table written to is digested'


def test_a_delete_of_a_row_of_another_project_is_a_leak(
    world: tuple[ForeignWitness, uuid.UUID, uuid.UUID, str],
) -> None:
    witness, _asker, other, conninfo = world
    witness.settle()
    with psycopg.connect(conninfo, autocommit=True) as conn:
        conn.execute('DELETE FROM jobs WHERE project_id = %s', (other,))
    leaks, asker_changed = witness.after_write('route')
    assert [leak.split(' in ')[0] for leak in leaks] == [
        'route: the rows of ' + witness.others[other] + ' changed'
    ]
    assert 'public.jobs' in leaks[0]
    assert not asker_changed


def test_an_update_of_a_row_of_another_project_is_a_leak(
    world: tuple[ForeignWitness, uuid.UUID, uuid.UUID, str],
) -> None:
    witness, _asker, other, conninfo = world
    witness.settle()
    with psycopg.connect(conninfo, autocommit=True) as conn:
        conn.execute("UPDATE jobs SET requested_by = 'intruder' WHERE project_id = %s", (other,))
    leaks, _ = witness.after_write('route')
    assert len(leaks) == 1
    assert 'public.jobs' in leaks[0]


def test_a_write_before_settle_is_not_charged_to_the_route(
    world: tuple[ForeignWitness, uuid.UUID, uuid.UUID, str],
) -> None:
    witness, _asker, other, conninfo = world
    with psycopg.connect(conninfo, autocommit=True) as conn:
        _job(conn, other)  # the seed of a route's set-up
    witness.settle()
    leaks, asker_changed = witness.after_write('route')
    assert leaks == []
    assert not asker_changed
    assert witness.table_comparisons == 0, 'a route that wrote nothing digests nothing'
