"""An install on the latest release upgrades to the code's head (pending the wave run: needs PostgreSQL 18).

v0.7.0 shipped ``0069_near_folds_fence`` and ``0070_transcript_link_key`` while the 0.8.0 branch had used both
numbers for other revisions, so a 0.7.0 install could not upgrade. A database left at a release's head has no
application grants yet (``schema_upgrade.upgrade`` grants the head's objects once it is there), so the rows are
seeded as the superuser. This module starts where an install of the
release stands and proves the way up:

1. Upgrading an empty database to the release's head revision (``released_revisions.RELEASES``) builds the
   schema the release shipped: its tables, check constraints (every closed list) and indexes equal the dump the
   release committed (``tests/db/released_schemas/<tag>.sql``, ``engine/crates/op_db/schema/head.sql`` of the
   tag, byte for byte; ``tests/storage/test_released_revisions.py`` pins its SHA-256). The released revisions are checksummed (``released_revisions.txt``), but a value they
   read at run time from outside the package (a model constant, a ``src/domain`` list, ``txt_search.sql``) is
   not; this comparison is what catches that drift.
2. That database, with the closed lists the release shipped (read from the dump, whatever the live code builds at
   the release's head: a released revision that reads a list from the live code builds today's list there) and
   rows in the tables the later revisions rewrite, upgrades to head; the catalogue then equals a fresh head's (the
   comparison of ``test_installed_catchup.py``) and the rows are where the later revisions put them.
"""

from __future__ import annotations

import re
from typing import TYPE_CHECKING

import psycopg
import pytest
from _schema_head import HEAD
from test_installed_catchup import CATALOGUE, catalogue

from scripts.db import migrate, released_revisions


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
