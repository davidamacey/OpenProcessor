"""``0074_processing_from_policy``: the retired policy switches become stages, the ledger reasons become
``stage_off``, and the downgrade moves them back (database tier, pending the wave run):

``.venv/bin/python -m pytest tests/db/test_processing_from_policy_migration.py -m db``

The installed state is the fresh head with ``0074`` taken away by Alembic's downgrade; rows are seeded, the
upgrade runs, and the rows are read back as the owner role.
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


if TYPE_CHECKING:
    from fixtures.postgres import PgDatabase

pytestmark = pytest.mark.db

PREVIOUS = '0073_project_processing'
REVISION = '0074_processing_from_policy'
FULL_WORKSPACE = {
    'detect': True, 'region': True, 'embed_crops': True, 'embed_frame': True, 'ocr': False,
    'near_duplicates': True, 'signals': False, 'clustering': True, 'previews': False,
}  # fmt: skip
FULL_LIBRARY = {**FULL_WORKSPACE, 'ocr': True, 'signals': True}


def _downgrade_to(pg: PgDatabase, revision: str) -> None:
    engine = pg.engine('owner')
    with engine.connect() as conn:
        cfg = migrate.alembic_config()
        cfg.attributes['connection'] = conn
        command.downgrade(cfg, revision)
        conn.commit()
    engine.dispose()


def _upgrade_to(pg: PgDatabase, revision: str) -> None:
    """Upgrade to ``revision`` and no further, so what this revision did is read before a later one moves it."""
    engine = pg.engine('owner')
    with engine.connect() as conn:
        cfg = migrate.alembic_config()
        cfg.attributes['connection'] = conn
        command.upgrade(cfg, revision)
        conn.commit()
    engine.dispose()


def _project(pg: PgDatabase, *, kind: str, policy: dict[str, Any] | None) -> uuid.UUID:
    project = make_project(pg)
    with psycopg.connect(pg.conninfo('super'), autocommit=True) as conn:
        conn.execute('UPDATE projects SET kind = %s WHERE id = %s', (kind, project))
        conn.execute(
            "INSERT INTO project_settings (project_id, updated_by, ingest_policy) VALUES (%s, 'test', %s)",
            (project, None if policy is None else json.dumps(policy)),
        )
    return project


def _settings(pg: PgDatabase, project: uuid.UUID) -> tuple[Any, Any, int]:
    with psycopg.connect(pg.conninfo('super'), autocommit=True) as conn:
        row = conn.execute(
            'SELECT ingest_policy, processing, revision FROM project_settings WHERE project_id = %s',
            (project,),
        ).fetchone()
    assert row is not None
    return row


def _photo(conn: psycopg.Connection[Any], project: uuid.UUID, *, media_kind: str) -> int:
    row = conn.execute(
        'INSERT INTO photos (project_id, image_id, imohash, storage_key, size_bytes, width, height, frame, '
        'decode_route, source, media_kind) VALUES (%s, %s, %s, %s, 10, 40, 30, 1, %s, %s, %s) '
        'RETURNING photo_key',
        (
            project, uuid.uuid4(), uuid.uuid4().bytes, f'source/{uuid.uuid4().hex}.jpg', 'gpu',
            'upload', media_kind,
        ),
    ).fetchone()  # fmt: skip
    assert row is not None
    return int(row[0])


def _analyser(conn: psycopg.Connection[Any], kind: str) -> int:
    row = conn.execute(
        'INSERT INTO analysers (kind, name, version, config_sha256) VALUES (%s, %s, %s, %s) '
        'RETURNING analyser_id',
        (kind, f'{kind}-test', '1', uuid.uuid4().hex),
    ).fetchone()
    assert row is not None
    return int(row[0])


def _ledger(pg: PgDatabase, photo: int) -> dict[str, tuple[str, str | None]]:
    with psycopg.connect(pg.conninfo('super'), autocommit=True) as conn:
        rows = conn.execute(
            'SELECT kind, state, reason FROM analysis_ledger WHERE photo_key = %s', (photo,)
        ).fetchall()
    return {k: (s, r) for k, s, r in rows}


def test_lazy_none_and_automatic_false_become_stages_and_the_policy_loses_them(
    pg_own: PgDatabase,
) -> None:
    _downgrade_to(pg_own, '0073_project_processing')
    lazy = _project(
        pg_own,
        kind='workspace',
        policy={'embedding': {'mode': 'lazy'}, 'clustering': {'automatic': True}},
    )
    none = _project(pg_own, kind='library', policy={'embedding': {'mode': 'none'}})
    manual = _project(
        pg_own,
        kind='workspace',
        policy={'embedding': {'mode': 'all'}, 'clustering': {'automatic': False}},
    )
    selected = _project(
        pg_own,
        kind='workspace',
        policy={
            'embedding': {'mode': 'selected', 'classes': ['car']},
            'clustering': {'automatic': True},
        },
    )
    untouched = _project(pg_own, kind='workspace', policy={'embedding': {'mode': 'all'}})
    never = _project(pg_own, kind='workspace', policy=None)
    before = {p: _settings(pg_own, p)[2] for p in (lazy, none, manual, selected, untouched, never)}

    _upgrade_to(pg_own, REVISION)  # read before the later revisions add their stages

    policy, processing, revision = _settings(pg_own, lazy)
    assert policy == {'embedding': {'mode': 'all'}}
    # clustering needs the object vectors, so it goes with them (a stored set that breaks the rules is refused)
    assert processing == {
        'preset': 'custom',
        'stages': {**FULL_WORKSPACE, 'embed_crops': False, 'clustering': False},
    }
    assert revision == before[lazy] + 1
    policy, processing, _ = _settings(pg_own, none)
    assert policy == {'embedding': {'mode': 'all'}}
    assert processing['stages'] == {
        **FULL_LIBRARY,
        'embed_crops': False,
        'embed_frame': False,
        'near_duplicates': False,
        'clustering': False,
    }
    policy, processing, _ = _settings(pg_own, manual)
    assert policy == {'embedding': {'mode': 'all'}}
    assert processing['stages'] == {**FULL_WORKSPACE, 'clustering': False}
    policy, processing, revision = _settings(pg_own, selected)
    assert policy == {
        'embedding': {'mode': 'selected', 'classes': ['car']}
    }  # the key goes, the rest stays
    assert processing is None  # nothing was switched off: the project stays on the default
    assert revision == before[selected] + 1
    assert _settings(pg_own, untouched)[2] == before[untouched]  # no retired key: not written
    assert _settings(pg_own, never) == (None, None, before[never])
    migrate.upgrade(pg_own.settings, super_user=pg_own.server.super_user)
    migrate.check(pg_own.settings)


def test_a_row_that_already_carries_a_choice_keeps_it_and_adds_the_switch(
    pg_own: PgDatabase,
) -> None:
    _downgrade_to(pg_own, PREVIOUS)
    project = _project(pg_own, kind='library', policy={'embedding': {'mode': 'lazy'}})
    chosen = {**FULL_LIBRARY, 'ocr': False}
    with psycopg.connect(pg_own.conninfo('super'), autocommit=True) as conn:
        conn.execute(
            'UPDATE project_settings SET processing = %s WHERE project_id = %s',
            (json.dumps({'preset': 'custom', 'stages': chosen}), project),
        )
    _upgrade_to(pg_own, REVISION)  # read before the later revisions add their stages
    assert _settings(pg_own, project)[1]['stages'] == {
        **chosen,
        'embed_crops': False,
        'clustering': False,
    }
    migrate.upgrade(pg_own.settings, super_user=pg_own.server.super_user)


def test_the_ledger_reasons_move_for_photos_and_a_videos_faces_row_keeps_its_own(
    pg_own: PgDatabase,
) -> None:
    _downgrade_to(pg_own, PREVIOUS)
    project = make_project(pg_own)
    with psycopg.connect(pg_own.conninfo('super'), autocommit=True) as conn:
        photo = _photo(conn, project, media_kind='photo')
        video = _photo(conn, project, media_kind='video')
        faces, text = _analyser(conn, 'face_detector'), _analyser(conn, 'text_reader')
        failed = _photo(conn, project, media_kind='photo')
        for key, kind, analyser, state, reason in (
            (photo, 'text_reader', text, 'skipped', 'text_disabled'),
            (photo, 'face_detector', faces, 'skipped', 'faces_disabled'),
            (video, 'face_detector', faces, 'skipped', 'faces_disabled'),
            (failed, 'text_reader', text, 'failed', 'engine'),
            (failed, 'face_detector', faces, 'skipped', 'staged'),
        ):
            conn.execute(
                'INSERT INTO analysis_ledger (photo_key, project_id, kind, analyser_id, state, reason) '
                'VALUES (%s, %s, %s, %s, %s, %s)',
                (key, project, kind, analyser, state, reason),
            )

    # this revision and no later one: 0077 moves a video's row too (tests/db/test_video_processing_migration.py)
    _upgrade_to(pg_own, REVISION)

    assert _ledger(pg_own, photo) == {
        'text_reader': ('skipped', 'stage_off'),
        'face_detector': ('skipped', 'stage_off'),
    }
    assert _ledger(pg_own, video) == {'face_detector': ('skipped', 'faces_disabled')}
    assert _ledger(pg_own, failed) == {
        'text_reader': ('failed', 'engine'),
        'face_detector': ('skipped', 'staged'),
    }

    # the upgrade replays to the same state (the installed-database catch-up may run it again)
    migrate.upgrade(pg_own.settings, super_user=pg_own.server.super_user)
    assert _ledger(pg_own, photo)['text_reader'] == ('skipped', 'stage_off')


def test_the_downgrade_moves_the_switches_and_the_reasons_back(pg_own: PgDatabase) -> None:
    project = make_project(pg_own)
    with psycopg.connect(pg_own.conninfo('super'), autocommit=True) as conn:
        conn.execute("UPDATE projects SET kind = 'library' WHERE id = %s", (project,))
        conn.execute(
            'INSERT INTO project_settings (project_id, updated_by, processing) VALUES (%s, %s, %s)',
            (
                project,
                'test',
                json.dumps(
                    {
                        'preset': 'custom',
                        'stages': {
                            **FULL_LIBRARY,
                            'embed_crops': False,
                            'clustering': False,
                            'ocr': False,
                        },
                    }
                ),
            ),
        )
        photo = _photo(conn, project, media_kind='photo')
        text, detector = _analyser(conn, 'text_reader'), _analyser(conn, 'detector')
        for kind, analyser in (
            ('text_reader', text),
            ('detector', detector),
            ('signals', detector),
        ):
            conn.execute(
                'INSERT INTO analysis_ledger (photo_key, project_id, kind, analyser_id, state, reason) '
                "VALUES (%s, %s, %s, %s, 'skipped', 'stage_off')",
                (photo, project, kind, analyser),
            )

    _downgrade_to(pg_own, PREVIOUS)

    policy, processing, _ = _settings(pg_own, project)
    assert policy == {'embedding': {'mode': 'lazy'}, 'clustering': {'automatic': False}}
    # the stages the old switches expressed are on again; the others keep their value
    assert processing['stages'] == {**FULL_LIBRARY, 'ocr': False}
    assert _ledger(pg_own, photo) == {'text_reader': ('skipped', 'text_disabled')}
    migrate.upgrade(pg_own.settings, super_user=pg_own.server.super_user)
