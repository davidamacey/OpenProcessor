"""The face and text purge scripts against a real PostgreSQL: what they print and what they refuse.

The removal itself is the runner's (``tests/erasure/test_erasure_purges.py``); here a dry run counts
and changes nothing, a run without ``--yes`` refuses, a face purge refuses while faces are on, and no
refusal writes an audit row.
"""

from __future__ import annotations

import json
from typing import TYPE_CHECKING

import psycopg
import pytest

from scripts import purge_face_data, purge_text_data


if TYPE_CHECKING:
    from fixtures.postgres import PgDatabase

pytestmark = pytest.mark.db


@pytest.fixture
def conn(pg: PgDatabase):
    with psycopg.connect(pg.conninfo('super'), autocommit=True) as c:
        c.execute('DELETE FROM privacy_purges')
        yield c


def _audit_rows(conn: psycopg.Connection) -> int:
    row = conn.execute('SELECT count(*) FROM privacy_purges').fetchone()
    assert row is not None
    return int(row[0])


def _counts_line(out: str) -> dict[str, int]:
    return json.loads(out.strip().splitlines()[-1])


def test_the_text_purge_counts_and_refuses_without_yes(
    pg_env: PgDatabase, conn: psycopg.Connection, capsys: pytest.CaptureFixture[str]
) -> None:
    assert purge_text_data.main(['--dry-run']) == 0
    assert set(_counts_line(capsys.readouterr().out)) == {'lines'}
    assert purge_text_data.main([]) == 2
    assert _audit_rows(conn) == 0


def test_the_face_purge_counts_and_refuses_without_yes_and_while_faces_are_on(
    pg_env: PgDatabase,
    conn: psycopg.Connection,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    assert purge_face_data.main(['--dry-run']) == 0
    assert set(_counts_line(capsys.readouterr().out)) == {'faces', 'persons', 'named_persons'}
    assert purge_face_data.main([]) == 2
    monkeypatch.setenv('OP_FACES_ENABLED', 'true')
    assert purge_face_data.main(['--yes']) == 2
    assert _audit_rows(conn) == 0
