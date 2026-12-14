"""Revision 0010b_ingest_profile_detectors on the harness database: it seeds the old pair shape
under the previous revision, upgrades, and reads the rows back. The pure rule (``reshape``) is
tested with no database in ``tests/curation/test_ingest_profile_reshape.py``.
"""

from __future__ import annotations

import uuid
from typing import TYPE_CHECKING, Any

import psycopg
import pytest
from _config_fixtures import make_project
from alembic import command
from psycopg import errors
from psycopg.types.json import Jsonb

from scripts.db import migrate
from src.db import schema_check
from src.db.repos.config_base import body_sha256


if TYPE_CHECKING:
    from fixtures.postgres import PgDatabase

pytestmark = pytest.mark.db

BEFORE = '0010_storage_record'
MAIN = {'model': 'birds', 'version': '2', 'input_size': 320}
SECOND = {'model': 'cls', 'labels_path': ''}


def _add(conn: Any, project: uuid.UUID, kind: str, name: str, body: dict[str, Any]) -> uuid.UUID:
    doc = conn.execute(
        'INSERT INTO config_documents (project_id, kind, name, current_revision, updated_by) '
        "VALUES (%s, %s, %s, 1, 'test') RETURNING id",
        (project, kind, name),
    ).fetchone()[0]
    conn.execute(
        'INSERT INTO config_revisions (config_id, revision, body, body_sha256, created_by) '
        "VALUES (%s, 1, %s, %s, 'test')",
        (doc, Jsonb(body), body_sha256(body)),
    )
    return doc


def _row(conn: Any, doc: uuid.UUID) -> tuple[Any, str]:
    return conn.execute(
        'SELECT body, body_sha256 FROM config_revisions WHERE config_id = %s AND revision = 1',
        (doc,),
    ).fetchone()


def test_the_revision_rewrites_stored_profiles_once_and_changes_nothing_else(
    pg: PgDatabase,
) -> None:
    # the project exists when the chain is downgraded, as on an install that holds projects
    project = make_project(pg, 'revision-detectors')
    engine = pg.engine('owner')
    cfg = migrate.alembic_config()
    with engine.connect() as conn:
        cfg.attributes['connection'] = conn
        command.downgrade(cfg, BEFORE)
        conn.commit()
    engine.dispose()

    pack_body = {'primary': MAIN, 'note': 'not an ingest profile'}
    with psycopg.connect(pg.conninfo('super'), autocommit=True) as conn:
        main_only = _add(conn, project, 'ingest_profile', 'main_only', {'primary': MAIN})
        pair = _add(conn, project, 'ingest_profile', 'pair', {'primary': MAIN, 'secondary': SECOND})
        listed = _add(conn, project, 'ingest_profile', 'listed', {'detectors': [MAIN]})
        other = _add(conn, project, 'prompt_pack', 'pack', pack_body)

    migrate.upgrade(pg.settings, super_user=pg.server.super_user)
    assert migrate.current(pg.settings) == schema_check.code_head()

    with psycopg.connect(pg.conninfo('super'), autocommit=True) as conn:
        for doc, expected in (
            (main_only, {'detectors': [MAIN]}),
            # 0010b writes the second detector as ``raw``; 0094 removes the key at the head of the chain
            (pair, {'detectors': [MAIN, SECOND]}),
            (listed, {'detectors': [MAIN]}),
        ):
            body, sha = _row(conn, doc)
            assert body == expected
            assert sha == body_sha256(expected)
        assert _row(conn, other) == (pack_body, body_sha256(pack_body))
        row = conn.execute(
            'SELECT description FROM config_revisions WHERE config_id = %s', (pair,)
        ).fetchone()
        assert row is not None
        note = row[0]
        assert note is not None
        assert 'removed from detector 2' in note
        # the append-only trigger is back on
        with pytest.raises(errors.IntegrityConstraintViolation, match='config_revision_immutable'):
            conn.execute(
                "UPDATE config_revisions SET created_by = 'x' WHERE config_id = %s", (pair,)
            )
