"""``0094_raw_detector_output``: a 0.7.0 ingest profile whose detector said ``"output": "raw"`` reads again after the
upgrade, and its revision history says what changed (database tier, pending the wave run):

``.venv/bin/python -m pytest tests/db/test_raw_detector_output_migration.py -m db``

The installed state is the fresh head with ``0094`` taken away by Alembic's downgrade (the revision's own downgrade
does nothing); rows are seeded as the superuser, the upgrade runs, and the rows are read back. The offline half (the
body rewrite and the note) is ``tests/domain/test_raw_detector_output_revision.py``.
"""

from __future__ import annotations

import json
import uuid
from typing import TYPE_CHECKING, Any

import psycopg
import pytest
from alembic import command
from fixtures.job_rows import make_project

from scripts.db import migrate
from src.db.repos.config_base import body_sha256
from src.schemas.curation.ingest_profile import IngestProfileBody


if TYPE_CHECKING:
    from fixtures.postgres import PgDatabase

pytestmark = pytest.mark.db

PREVIOUS = '0093_outbound_fallback_check'
RAW_V1 = {
    'detectors': [{'model': 'yolov11_small_trt_end2end'}, {'model': 'second', 'output': 'raw'}]
}
RAW_V2 = {
    'detectors': [
        {'model': 'yolov11_small_trt_end2end', 'input_size': 640},
        {'model': 'second', 'output': 'raw'},
    ]
}
CLEAN = {'detectors': [{'model': 'yolov11_small_trt_end2end'}]}


def _downgrade_to(pg: PgDatabase, revision: str) -> None:
    engine = pg.engine('owner')
    with engine.connect() as conn:
        cfg = migrate.alembic_config()
        cfg.attributes['connection'] = conn
        command.downgrade(cfg, revision)
        conn.commit()
    engine.dispose()


def _profile(pg: PgDatabase, project: uuid.UUID, bodies: list[dict[str, Any]]) -> uuid.UUID:
    """An ingest profile of the project with one revision per body, the last one current and active."""
    with psycopg.connect(pg.conninfo('super'), autocommit=True) as conn:
        row = conn.execute(
            'INSERT INTO config_documents (project_id, kind, name, current_revision, updated_by) '
            "VALUES (%s, 'ingest_profile', %s, %s, 'test') RETURNING id",
            (project, f'p{uuid.uuid4().hex[:8]}', len(bodies)),
        ).fetchone()
        assert row is not None
        config = row[0]
        for number, body in enumerate(bodies, start=1):
            conn.execute(
                'INSERT INTO config_revisions (config_id, revision, body, body_sha256, description, '
                "created_by) VALUES (%s, %s, %s, %s, %s, 'test')",
                (config, number, json.dumps(body), body_sha256(body), f'rev {number}'),
            )
        conn.execute(
            'INSERT INTO config_activations (project_id, axis, kind, config_id, revision, '
            "activated_by) VALUES (%s, 'ingest_profile', 'ingest_profile', %s, %s, 'test')",
            (project, config, len(bodies)),
        )
    return config


def _revisions(pg: PgDatabase, config: uuid.UUID) -> list[tuple[Any, str, str]]:
    with psycopg.connect(pg.conninfo('super'), autocommit=True) as conn:
        return conn.execute(
            'SELECT body, body_sha256, description FROM config_revisions WHERE config_id = %s '
            'ORDER BY revision',
            (config,),
        ).fetchall()


def test_a_raw_profile_reads_after_the_upgrade_and_its_history_says_why(pg_own: PgDatabase) -> None:
    _downgrade_to(pg_own, PREVIOUS)
    project = make_project(pg_own)
    raw = _profile(pg_own, project, [RAW_V1, RAW_V2])
    clean = _profile(pg_own, make_project(pg_own), [CLEAN])
    clean_before = _revisions(pg_own, clean)

    migrate.upgrade(pg_own.settings, super_user=pg_own.server.super_user)

    rows = _revisions(pg_own, raw)
    assert len(rows) == 2, 'no revision is added or dropped: the activation keeps its revision'
    for (body, sha, description), number in zip(rows, (1, 2), strict=True):
        assert all('output' not in d for d in body['detectors'])
        IngestProfileBody.model_validate(body)
        assert sha == body_sha256(body)
        assert description.startswith(
            f'rev {number} 0.8.0 upgrade: "output": "raw" removed from detector 2;'
        )
    assert _revisions(pg_own, clean) == clean_before
    migrate.check(pg_own.settings)


def test_a_replay_changes_nothing(pg_own: PgDatabase) -> None:
    _downgrade_to(pg_own, PREVIOUS)
    project = make_project(pg_own)
    raw = _profile(pg_own, project, [RAW_V1])
    migrate.upgrade(pg_own.settings, super_user=pg_own.server.super_user)
    once = _revisions(pg_own, raw)

    _downgrade_to(pg_own, PREVIOUS)
    migrate.upgrade(pg_own.settings, super_user=pg_own.server.super_user)

    assert _revisions(pg_own, raw) == once


def test_the_append_only_trigger_is_on_again_after_the_upgrade(pg_own: PgDatabase) -> None:
    _downgrade_to(pg_own, PREVIOUS)
    project = make_project(pg_own)
    raw = _profile(pg_own, project, [RAW_V1])
    migrate.upgrade(pg_own.settings, super_user=pg_own.server.super_user)
    with (
        psycopg.connect(pg_own.conninfo('super'), autocommit=True) as conn,
        pytest.raises(
            psycopg.errors.IntegrityConstraintViolation, match='config_revision_immutable'
        ),
    ):
        conn.execute(
            "UPDATE config_revisions SET description = 'edited' WHERE config_id = %s", (raw,)
        )
