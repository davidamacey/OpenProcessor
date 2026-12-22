"""An install on the latest release upgrades to the code's head (pending the wave run: needs PostgreSQL 18).

v0.7.0 shipped ``0069_near_folds_fence`` and ``0070_transcript_link_key`` while the 0.8.0 branch had used both
numbers for other revisions, so a 0.7.0 install could not upgrade. A database left at a release's head has no
application grants yet (``schema_upgrade.upgrade`` grants the head's objects once it is there), so the rows are
seeded as the superuser. This module starts where an install of the
release stands and proves the way up:

1. Upgrading an empty database to the release's head revision (``released_revisions.RELEASES``) builds the
   schema the release shipped: its tables, check constraints (every closed list) and indexes equal the dump the
   release committed (``tests/db/released_schemas/<tag>.sql``, the ``pg_dump`` of the
   tag's head, byte for byte; ``tests/storage/test_released_revisions.py`` pins its SHA-256). The released revisions are checksummed (``released_revisions.txt``) and read nothing from live
   application code (``tests/storage/test_released_revisions_self_contained.py``); this comparison proves it end to
   end, on the schema the revisions build.
2. That database, with the closed lists the release shipped (read from the dump, which is what the released revisions build) and
   rows in the tables the later revisions rewrite, upgrades to head; the catalogue then equals a fresh head's (the
   comparison of ``test_installed_catchup.py``) and the rows are where the later revisions put them.
3. The rows the release acceptance upgrade seeds (ingest profiles with a fused and a raw detector, a region profile
   with ``identity_text``, an open-vocabulary set that ran on ingest, a lazy embedding policy, a paused plate job)
   land where ``0071``, ``0074``, ``0076``, ``0078`` and ``0094`` put them.
"""

from __future__ import annotations

import json
import re
import uuid
from pathlib import Path
from typing import TYPE_CHECKING, Any

import psycopg
import pytest
from _schema_head import HEAD
from fixtures.job_rows import make_project
from test_installed_catchup import CATALOGUE, catalogue

from scripts.db import migrate, released_revisions
from src.db.repos.config_base import body_sha256
from src.schemas.curation.ingest_profile import IngestProfileBody


if TYPE_CHECKING:
    from fixtures.postgres import PgDatabase

pytestmark = pytest.mark.db

RELEASE = released_revisions.RELEASES[-1]

# pg_dump of the release's head covers every schema; the per-space tables of ``vec`` are made after the upgrade
# (the core library), so only the schemas the revisions own are compared.
SCHEMAS = ('public', 'txt')
_TABLE = re.compile(r'^CREATE TABLE (\w+)\.(\w+) \($', re.MULTILINE)
_INLINE_CHECK = re.compile(r'^    CONSTRAINT (\w+) (CHECK \(.*\)),?$')
_ADDED_CHECK = re.compile(r'^    ADD CONSTRAINT (\w+) (CHECK \(.*\))( NOT VALID)?;$')
_ALTER_TABLE = re.compile(r'^ALTER TABLE (?:ONLY )?(\w+)\.(\w+)$')
_INDEX = re.compile(r'^(CREATE (?:UNIQUE )?INDEX \w+ ON (?:ONLY )?(\w+)\.\w+ .*);$', re.MULTILINE)

PROJECT_ID = '01937c4e-0000-7000-8000-00000000a070'
LINK_KEY = 'opentranscribe_link'


def _dump_objects(text: str) -> dict[str, set[tuple[str, ...]]]:
    """Tables, check constraints and plain indexes of the release dump, in the words ``pg_get_*def`` uses."""
    tables: set[tuple[str, ...]] = {(s, t) for s, t in _TABLE.findall(text) if s in SCHEMAS}
    checks: set[tuple[str, ...]] = set()
    current: tuple[str, str] | None = None
    for line in text.splitlines():
        if m := _TABLE.match(line) or _ALTER_TABLE.match(line):
            current = (m[1], m[2])
            continue
        if current is None or current[0] not in SCHEMAS:
            continue
        if m := _INLINE_CHECK.match(line):
            checks.add((*current, m[1], m[2]))
        elif m := _ADDED_CHECK.match(line):
            checks.add((*current, m[1], m[2] + (m[3] or '')))
        elif not line.startswith('    '):
            current = None
    indexes: set[tuple[str, ...]] = {
        (schema, _normalise(statement))
        for statement, schema in _INDEX.findall(text)
        if schema in SCHEMAS
    }
    return {'tables': tables, 'checks': checks, 'indexes': indexes}


def _normalise(index_def: str) -> str:
    """``ON ONLY`` is how pg_dump writes an index of a partitioned table; ``pg_get_indexdef`` may not. The dump
    runs with an empty ``search_path`` and qualifies every name with ``public.``; the live definition does not."""
    return index_def.replace(' ON ONLY ', ' ON ').replace('public.', '')


def _database_objects(pg: PgDatabase) -> dict[str, set[tuple[str, ...]]]:
    with psycopg.connect(pg.conninfo('super'), autocommit=True) as conn:
        tables = conn.execute(
            'SELECT n.nspname, c.relname FROM pg_class c JOIN pg_namespace n ON n.oid = c.relnamespace '
            "WHERE n.nspname = ANY(%s) AND c.relkind IN ('r', 'p')",
            (list(SCHEMAS),),
        ).fetchall()
        checks = conn.execute(
            'SELECT n.nspname, c.relname, k.conname, pg_get_constraintdef(k.oid) FROM pg_constraint k '
            'JOIN pg_class c ON c.oid = k.conrelid JOIN pg_namespace n ON n.oid = c.relnamespace '
            "WHERE n.nspname = ANY(%s) AND k.contype = 'c'",
            (list(SCHEMAS),),
        ).fetchall()
        indexes = conn.execute(
            'SELECT n.nspname, pg_get_indexdef(i.indexrelid) FROM pg_index i '
            'JOIN pg_class ic ON ic.oid = i.indexrelid JOIN pg_namespace n ON n.oid = ic.relnamespace '
            'WHERE n.nspname = ANY(%s) AND NOT EXISTS '
            '(SELECT 1 FROM pg_constraint k WHERE k.conindid = i.indexrelid AND k.contype IN (%s, %s, %s))',
            (list(SCHEMAS), 'p', 'u', 'x'),
        ).fetchall()
    return {
        'tables': {tuple(r) for r in tables},
        'checks': {tuple(r) for r in checks},
        'indexes': {(s, _normalise(d)) for s, d in indexes},
    }


def _at_release(pg: PgDatabase) -> None:
    migrate.upgrade(pg.settings, super_user=pg.server.super_user, revision=RELEASE.head)
    assert migrate.current(pg.settings) == RELEASE.head


def _install_of_the_release(pg: PgDatabase) -> None:
    """The database an install of the release holds: the release's head, with each check constraint the dump lists
    as it shipped (a drop and an add of the dump's definition; the tables are empty)."""
    _at_release(pg)
    shipped = _dump_objects(RELEASE.schema.read_text(encoding='utf-8'))
    drifted = sorted(shipped['checks'] - _database_objects(pg)['checks'])
    with psycopg.connect(pg.conninfo('super'), autocommit=True) as conn:
        for schema, table, name, definition in drifted:
            conn.execute(f'ALTER TABLE {schema}.{table} DROP CONSTRAINT {name}')
            conn.execute(f'ALTER TABLE {schema}.{table} ADD CONSTRAINT {name} {definition}')
    built = _database_objects(pg)
    for kind, objects in shipped.items():
        assert built[kind] == objects, kind


def test_the_release_head_builds_the_schema_the_release_shipped(pg_empty: PgDatabase) -> None:
    _at_release(pg_empty)
    shipped = _dump_objects(RELEASE.schema.read_text(encoding='utf-8'))
    built = _database_objects(pg_empty)
    assert shipped['tables'], 'the dump parser found no table'
    assert shipped['checks'], 'the dump parser found no check constraint'
    for kind in shipped:
        missing = sorted(shipped[kind] - built[kind])
        extra = sorted(built[kind] - shipped[kind])
        assert (missing, extra) == ([], []), f'{RELEASE.tag} {kind}'


def _seed_release_rows(pg: PgDatabase) -> None:
    """Rows a v0.7.0 install holds in the tables the later revisions widen or rename (the 0.7.0 table names)."""
    with psycopg.connect(pg.conninfo('super'), autocommit=True) as conn:
        conn.execute(
            'INSERT INTO deployment_settings (key, value, updated_by) VALUES (%s, %s::jsonb, %s)',
            (LINK_KEY, '{"state": "connected"}', 'system'),
        )
        conn.execute("INSERT INTO project_slugs (slug) VALUES ('upgrade-from-070')")
        conn.execute(
            'INSERT INTO projects (id, slug, display_name, status, storage_prefix, model_prefix, '
            'mlflow_experiment, created_by) VALUES (%s, %s, %s, %s, %s, %s, %s, %s)',
            (
                PROJECT_ID,
                'upgrade-from-070',
                'Upgrade from 0.7.0',
                'active',
                'projects/upgrade-from-070/',
                'models/upgrade-from-070/',
                'upgrade-from-070',
                'system',
            ),
        )
        conn.execute(
            'INSERT INTO identity_text_policies (project_id, mode, raw_retention_days, updated_by) '
            'VALUES (%s, %s, %s, %s)',
            (PROJECT_ID, 'raw', 30, 'system'),
        )


def test_an_install_of_the_release_upgrades_to_the_fresh_head(
    pg: PgDatabase, pg_empty: PgDatabase
) -> None:
    fresh = catalogue(pg)
    _install_of_the_release(pg_empty)
    _seed_release_rows(pg_empty)

    migrate.upgrade(pg_empty.settings, super_user=pg_empty.server.super_user)

    assert migrate.current(pg_empty.settings) == HEAD
    upgraded = catalogue(pg_empty)
    for kind in CATALOGUE:
        missing = sorted(set(fresh[kind]) - set(upgraded[kind]), key=repr)
        extra = sorted(set(upgraded[kind]) - set(fresh[kind]), key=repr)
        assert (missing, extra) == ([], []), kind
    migrate.check(pg_empty.settings)
    with psycopg.connect(pg_empty.conninfo('super'), autocommit=True) as conn:
        link = conn.execute(
            'SELECT value FROM deployment_settings WHERE key = %s', (LINK_KEY,)
        ).fetchone()
        policy = conn.execute(
            'SELECT plate_mode, raw_retention_days FROM privacy_policies WHERE project_id = %s',
            (PROJECT_ID,),
        ).fetchone()
        old_table = conn.execute("SELECT to_regclass('public.identity_text_policies')").fetchone()
    assert link == ({'state': 'connected'},)
    assert policy == ('raw', 30)
    assert old_table == (None,)


FUSED_AND_RAW = {
    'detectors': [
        {'model': 'yolov11_small_trt_end2end', 'output': 'fused'},
        {'model': 'second', 'output': 'raw'},
    ]
}
ONLY_FUSED = {'detectors': [{'model': 'yolov11_small_trt_end2end', 'output': 'fused'}]}
NOTE = '0.8.0 upgrade: "output": "raw" removed from detector 2;'


def _document(
    conn: psycopg.Connection[Any],
    project: uuid.UUID,
    kind: str,
    bodies: list[dict[str, Any]],
    *,
    axis: str | None = None,
) -> uuid.UUID:
    """A config document of the project with one revision per body (the last one current), activated on ``axis``."""
    row = conn.execute(
        'INSERT INTO config_documents (project_id, kind, name, current_revision, updated_by) '
        "VALUES (%s, %s, %s, %s, 'test') RETURNING id",
        (project, kind, f'd{uuid.uuid4().hex[:8]}', len(bodies)),
    ).fetchone()
    assert row is not None
    for number, body in enumerate(bodies, start=1):
        conn.execute(
            'INSERT INTO config_revisions (config_id, revision, body, body_sha256, description, '
            "created_by) VALUES (%s, %s, %s, %s, %s, 'test')",
            (row[0], number, json.dumps(body), body_sha256(body), f'rev {number}'),
        )
    if axis is not None:
        conn.execute(
            'INSERT INTO config_activations (project_id, axis, kind, config_id, revision, activated_by) '
            "VALUES (%s, %s, %s, %s, %s, 'test')",
            (project, axis, kind, row[0], len(bodies)),
        )
    return row[0]


def _settings_row(
    conn: psycopg.Connection[Any], project: uuid.UUID, policy: dict[str, Any] | None
) -> None:
    conn.execute(
        'INSERT INTO project_settings (project_id, updated_by, ingest_policy) VALUES (%s, %s, %s)',
        (project, 'test', None if policy is None else json.dumps(policy)),
    )


def _one(conn: psycopg.Connection[Any], query: str, params: tuple[Any, ...]) -> tuple[Any, ...]:
    row = conn.execute(query, params).fetchone()
    assert row is not None, query
    return row


def _seed_profiles_and_policies(pg: PgDatabase) -> dict[str, Any]:
    """What the acceptance upgrade seeds through the API, as rows of the 0.7.0 tables: ingest profiles with a
    fused and a raw detector, a region profile with ``identity_text``, an open-vocabulary set that ran on ingest,
    an ingest policy with a lazy embedding, and a paused ``library_identity_text`` job."""
    ingest, vocab, lazy, plain = (make_project(pg) for _ in range(4))
    with psycopg.connect(pg.conninfo('super'), autocommit=True) as conn:
        conn.execute('UPDATE projects SET kind = %s WHERE id = %s', ('library', vocab))
        profiles = _document(conn, ingest, 'ingest_profile', [FUSED_AND_RAW], axis='ingest_profile')
        fused_only = _document(conn, ingest, 'ingest_profile', [ONLY_FUSED])
        region = _document(
            conn,
            ingest,
            'region_profile',
            [{'name': 'p', 'identity_text': True, '_identity_text_comment': 'c'}],
            axis='detection_profile',
        )
        open_set = _document(
            conn,
            vocab,
            'open_vocab_set',
            [{'targets': [], 'run_on_ingest': True}],
            axis='open_vocab',
        )
        _settings_row(conn, vocab, None)
        _settings_row(
            conn, lazy, {'embedding': {'mode': 'lazy'}, 'clustering': {'automatic': True}}
        )
        _settings_row(conn, plain, {'embedding': {'mode': 'all'}})
        job = conn.execute(
            'INSERT INTO jobs (project_id, kind, queue, status, params, requested_by, max_queue_wait, '
            'auto_resume, pause_reason, pause_requested_at) VALUES (%s, %s, %s, %s, %s, %s, '
            "interval '1 day', true, 'user', now()) RETURNING id",
            (
                vocab,
                'library_identity_text',
                'library',
                'paused',
                json.dumps({'include_identity_text': True}),
                'test',
            ),
        ).fetchone()
        assert job is not None
    return {
        'ingest': ingest,
        'vocab': vocab,
        'lazy': lazy,
        'plain': plain,
        'profile': profiles,
        'fused_only': fused_only,
        'region': region,
        'open_set': open_set,
        'job': job[0],
    }


def test_the_seeded_rows_land_where_each_revision_puts_them(
    pg_empty: PgDatabase,
) -> None:
    """0071 (fused removed), 0094 (raw removed with a note), 0074 (lazy policy becomes stages), 0076 (identity
    text names), 0078 (``run_on_ingest`` turns the stage on): what the acceptance run seeds in a 0.7.0 install."""
    _install_of_the_release(pg_empty)
    seeded = _seed_profiles_and_policies(pg_empty)

    migrate.upgrade(pg_empty.settings, super_user=pg_empty.server.super_user)

    with psycopg.connect(pg_empty.conninfo('super'), autocommit=True) as conn:
        body, sha, description = _one(
            conn,
            'SELECT body, body_sha256, description FROM config_revisions WHERE config_id = %s',
            (seeded['profile'],),
        )
        assert body == {'detectors': [{'model': 'yolov11_small_trt_end2end'}, {'model': 'second'}]}
        IngestProfileBody.model_validate(body)
        assert sha == body_sha256(body)
        assert description.startswith(f'rev 1 {NOTE}')
        body, description = _one(
            conn,
            'SELECT body, description FROM config_revisions WHERE config_id = %s',
            (seeded['fused_only'],),
        )
        assert body == {'detectors': [{'model': 'yolov11_small_trt_end2end'}]}
        assert description == 'rev 1', 'a profile with no raw detector gets no note'
        active = _one(
            conn,
            'SELECT config_id, revision FROM config_activations WHERE project_id = %s AND axis = %s',
            (seeded['ingest'], 'ingest_profile'),
        )
        assert active == (seeded['profile'], 1), 'the activation keeps its revision'

        (region_body,) = _one(
            conn, 'SELECT body FROM config_revisions WHERE config_id = %s', (seeded['region'],)
        )
        assert region_body == {'name': 'p', 'plate_text': True, '_plate_text_comment': 'c'}

        (set_body,) = _one(
            conn, 'SELECT body FROM config_revisions WHERE config_id = %s', (seeded['open_set'],)
        )
        assert 'run_on_ingest' not in set_body
        (vocab_processing,) = _one(
            conn,
            'SELECT processing FROM project_settings WHERE project_id = %s',
            (seeded['vocab'],),
        )
        assert vocab_processing['stages']['open_vocab'] is True

        policy, processing = _one(
            conn,
            'SELECT ingest_policy, processing FROM project_settings WHERE project_id = %s',
            (seeded['lazy'],),
        )
        assert policy == {'embedding': {'mode': 'all'}}
        assert processing['stages']['embed_crops'] is False
        assert processing['stages']['clustering'] is False
        assert processing['stages']['embed_frame'] is True
        policy, processing = _one(
            conn,
            'SELECT ingest_policy, processing FROM project_settings WHERE project_id = %s',
            (seeded['plain'],),
        )
        assert policy == {'embedding': {'mode': 'all'}}
        assert processing is None, 'a policy that says nothing retired leaves the choice alone'

        job = _one(
            conn,
            'SELECT kind, status, pause_reason, auto_resume, params FROM jobs WHERE id = %s',
            (seeded['job'],),
        )
        assert job == ('library_plates', 'paused', 'user', True, {'include_plate_text': True})
    migrate.check(pg_empty.settings)


PROMOTED_SEED = (
    Path(__file__).resolve().parents[2]
    / 'scripts'
    / 'release'
    / 'upgrade_seed'
    / 'promoted_model.sql'
)
CHECKPOINT = '/var/lib/openprocessor/training_runs/acc-legacy/best.pt'
LIVE_PROMOTION = (
    'SELECT p.triton_model_name, p.triton_version, m.labels, r.manifest -> %s ->> %s '
    'FROM promotions p JOIN models m ON m.id = p.model_id JOIN jobs j ON j.id = p.job_id '
    "JOIN training_runs r ON r.job_id = (j.params ->> 'run_job_id')::uuid "
    'WHERE p.superseded_at IS NULL AND p.triton_model_name = %s'
)
#: The same read of the head, where revision 0110 has renamed the columns.
LIVE_PROMOTION_AT_HEAD = LIVE_PROMOTION.replace('triton_model_name', 'served_name').replace(
    'triton_version', 'served_version'
)


def test_the_promoted_model_seed_is_a_live_promotion_before_and_after_the_upgrade(
    pg_empty: PgDatabase,
) -> None:
    """``scripts/release/upgrade_seed/promoted_model.sql`` run as the owner role, with the settings the acceptance
    run sets, leaves what ``model_registry.promoted_source`` reads: the live promotion, the run behind it and the
    checkpoint path its manifest records; the upgrade to head keeps all of it."""
    _install_of_the_release(pg_empty)
    make_project(pg_empty, 'acc-legacy')
    settings = {
        'op.scope': 'deployment',
        'acc.slug': 'acc-legacy',
        'acc.name': 'acc_legacy_pr',
        'acc.ckpt': CHECKPOINT,
        'acc.classes': json.dumps(['person', 'traffic light']),
    }
    with psycopg.connect(pg_empty.conninfo('owner')) as conn:
        for key, value in settings.items():
            conn.execute('SELECT set_config(%s, %s, true)', (key, value))
        conn.execute(PROMOTED_SEED.read_text(encoding='utf-8'))

    want = ('acc_legacy_pr', 1, ['person', 'traffic light'], CHECKPOINT)
    for stage in ('release', 'head'):
        if stage == 'head':
            migrate.upgrade(pg_empty.settings, super_user=pg_empty.server.super_user)
        query = LIVE_PROMOTION if stage == 'release' else LIVE_PROMOTION_AT_HEAD
        with psycopg.connect(pg_empty.conninfo('super'), autocommit=True) as conn:
            found = conn.execute(query, ('results', 'checkpoint_path', 'acc_legacy_pr')).fetchall()
        assert found == [want], stage
