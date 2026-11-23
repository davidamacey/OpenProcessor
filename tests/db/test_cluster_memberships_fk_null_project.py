"""A membership of a partition that does not exist is refused, whatever project it names (02d section 6, X-1).

The composite key ``(partition_id, project_id)`` is MATCH SIMPLE: the single-column key on
``partition_id`` is what holds when the insert leaves the project to the parent-copy trigger.
"""

from __future__ import annotations

import uuid
from typing import TYPE_CHECKING

import psycopg
import pytest
from _research_seed import add_membership, make_partition, make_project
from psycopg import errors


if TYPE_CHECKING:
    from fixtures.postgres import PgDatabase

pytestmark = pytest.mark.db


@pytest.fixture
def conn(pg: PgDatabase):
    with psycopg.connect(pg.conninfo('super'), autocommit=True) as c:
        yield c


def test_a_membership_of_a_missing_partition_is_refused(conn) -> None:
    with pytest.raises((errors.ForeignKeyViolation, errors.NotNullViolation)):
        add_membership(conn, uuid.uuid4(), 1)


def test_a_membership_of_a_real_partition_is_accepted(conn) -> None:
    partition = make_partition(conn, make_project(conn, f'p{uuid.uuid4().hex[:12]}'), target='face')
    add_membership(conn, partition, 1)
    assert conn.execute(
        'SELECT count(*) FROM cluster_memberships WHERE partition_id = %s', (partition,)
    ).fetchone() == (1,)


def test_the_partition_cluster_key_is_checked_the_same_way(conn) -> None:
    with pytest.raises((errors.ForeignKeyViolation, errors.NotNullViolation)):
        conn.execute(
            'INSERT INTO partition_clusters (partition_id, cluster_uid, display_no, transition, size) '
            "VALUES (%s, %s, 1, 'new', 1)",
            (uuid.uuid4(), uuid.uuid4()),
        )
