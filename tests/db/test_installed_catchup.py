"""``0040_installed_catchup`` brings an install that applied 0039 before three in-place edits to a fresh head.

The installed state is made from a fresh head by taking away what the edits added after the install had run
the revisions (measured on the first install, at ``0039_phone_sync``): the whole of ``0038_sharing`` (its own
downgrade), the moment search's two word indexes and two key readers of ``0037``, and the
``double precision`` of ``membership_state.position`` (back to ``numeric``). Upgraded to head, the catalogue
then equals a fresh head's: tables, columns with types, indexes, constraints, functions, triggers, policies
and grants.
"""

from __future__ import annotations

import decimal
from typing import TYPE_CHECKING, Any

import psycopg
import pytest
from _schema_head import HEAD
from alembic import op
from alembic.operations import Operations
from alembic.runtime.migration import MigrationContext

from scripts.db import migrate
from src.db.migrations.schema_0037 import moment_search
from src.db.migrations.schema_0038 import apply as sharing
from src.db.migrations.schema_0040 import apply as catch_up
from src.db.migrations.schema_0041 import apply as motion_clips
from src.db.migrations.schema_0047 import apply as colour_strengths
from src.db.migrations.schema_0048 import apply as phone_features
from src.db.migrations.schema_0049 import apply as library_scan_queue
from src.db.migrations.schema_0051 import (
    changes as graph_changes,
    definer as graph_definer,
    tables as graph_tables,
)
from src.db.migrations.schema_0053 import apply as autovacuum_tuning
from src.db.migrations.schema_0058 import apply as plate_text_library
from src.db.migrations.schema_0059 import apply as plate_text_count
from src.db.migrations.schema_0060 import apply as model_residency_key
from src.db.migrations.schema_0098 import apply as unused_schema
from src.db.migrations.schema_0099 import apply as unbuilt_research
from src.db.migrations.schema_0115 import apply as share_places
from src.services.curation.list_cursor import encode_cursor, encode_value


if TYPE_CHECKING:
    from fixtures.postgres import PgDatabase

pytestmark = pytest.mark.db

INSTALLED = '0039_phone_sync'
_SCHEMAS = "('public', 'vec', 'txt')"

# Each query returns rows that name an object by schema and name, never by oid, so two databases compare.
CATALOGUE: dict[str, str] = {
    'relations': f"""
SELECT n.nspname, c.relname, c.relkind::text, c.relrowsecurity, c.relforcerowsecurity,
       c.relowner::regrole::text,
       ARRAY(SELECT a::text FROM unnest(coalesce(c.relacl, '{{}}'::aclitem[])) a ORDER BY 1)
  FROM pg_class c JOIN pg_namespace n ON n.oid = c.relnamespace
 WHERE n.nspname IN {_SCHEMAS} AND c.relkind IN ('r', 'p', 'v', 'm', 'S', 'f')""",
    'columns': f"""
SELECT n.nspname, c.relname, a.attname, format_type(a.atttypid, a.atttypmod), a.attnotnull,
       pg_get_expr(d.adbin, d.adrelid), a.attidentity::text, a.attgenerated::text,
       row_number() OVER (PARTITION BY c.oid ORDER BY a.attnum),
       ARRAY(SELECT x::text FROM unnest(coalesce(a.attacl, '{{}}'::aclitem[])) x ORDER BY 1)
  FROM pg_attribute a JOIN pg_class c ON c.oid = a.attrelid
  JOIN pg_namespace n ON n.oid = c.relnamespace
  LEFT JOIN pg_attrdef d ON d.adrelid = a.attrelid AND d.adnum = a.attnum
 WHERE n.nspname IN {_SCHEMAS} AND c.relkind IN ('r', 'p', 'v', 'm', 'f')
   AND a.attnum > 0 AND NOT a.attisdropped""",
    'indexes': f"""
SELECT n.nspname, ic.relname, pg_get_indexdef(i.indexrelid), i.indisvalid, i.indisready
  FROM pg_index i JOIN pg_class ic ON ic.oid = i.indexrelid
  JOIN pg_namespace n ON n.oid = ic.relnamespace
 WHERE n.nspname IN {_SCHEMAS}""",
    'constraints': f"""
SELECT n.nspname, c.relname, k.conname, k.contype::text, pg_get_constraintdef(k.oid), k.convalidated
  FROM pg_constraint k JOIN pg_class c ON c.oid = k.conrelid
  JOIN pg_namespace n ON n.oid = c.relnamespace
 WHERE n.nspname IN {_SCHEMAS}""",
    'functions': f"""
SELECT n.nspname, p.proname || '(' || pg_get_function_identity_arguments(p.oid) || ')',
       CASE WHEN p.prokind IN ('a', 'w') THEN p.prokind::text ELSE pg_get_functiondef(p.oid) END,
       p.proowner::regrole::text,
       ARRAY(SELECT a::text FROM unnest(coalesce(p.proacl, '{{}}'::aclitem[])) a ORDER BY 1)
  FROM pg_proc p JOIN pg_namespace n ON n.oid = p.pronamespace
 WHERE n.nspname IN {_SCHEMAS}""",
    'triggers': f"""
SELECT n.nspname, c.relname, t.tgname, pg_get_triggerdef(t.oid), t.tgenabled::text
  FROM pg_trigger t JOIN pg_class c ON c.oid = t.tgrelid
  JOIN pg_namespace n ON n.oid = c.relnamespace
 WHERE n.nspname IN {_SCHEMAS} AND NOT t.tgisinternal""",
    'policies': f"""
SELECT schemaname, tablename, policyname, permissive, roles::text[], cmd, qual, with_check
  FROM pg_policies WHERE schemaname IN {_SCHEMAS}""",
}


def _hashable(row: tuple[Any, ...]) -> tuple[Any, ...]:
    return tuple(tuple(v) if isinstance(v, list) else v for v in row)


def catalogue(pg: PgDatabase) -> dict[str, list[tuple[Any, ...]]]:
    with psycopg.connect(pg.conninfo('super'), autocommit=True) as conn:
        return {
            kind: sorted((_hashable(r) for r in conn.execute(query).fetchall()), key=repr)
            for kind, query in CATALOGUE.items()
        }


def _make_installed(pg: PgDatabase) -> None:
    """A fresh head back to what the first install held at ``0039_phone_sync`` (``0041`` is a revision of its
    own: its downgrade puts the prepared copies' ``video_key`` back)."""
    engine = pg.engine('owner')
    with engine.begin() as conn, Operations.context(MigrationContext.configure(conn)):
        share_places.downgrade_all()  # 0115 refers to the share links, which 0038's downgrade drops below
        # 0099 and 0098 drop tables and columns the revisions after 0039 still index (0055 and later): their own
        # downgrades put them back, and their upgrades, which run again below, drop them
        unbuilt_research.downgrade_all()
        unused_schema.downgrade_all()  # 0098 follows 0097
        model_residency_key.downgrade_all()  # 0060 follows 0059: its own downgrade
        plate_text_count.downgrade_all()  # 0059 follows 0058: its own downgrade
        # 0088's stored digest follows hdr_kind (0048) in the table: 0048's downgrade drops hdr_kind and its upgrade adds
        # it back at the end, so the digest goes first and 0088's upgrade, which runs again below, adds it after
        op.execute('ALTER TABLE photo_capture DROP COLUMN camera_digest')
        # 0082's generated search keys of a video's plate readings call txt.deletion_keys, which 0058's downgrade
        # drops: the columns go first (the 0082 upgrade, which runs again below, adds them back)
        op.execute('ALTER TABLE video_still_boxes DROP COLUMN text_del_keys, DROP COLUMN text_key')
        plate_text_library.downgrade_all()  # 0058 follows 0057: its own downgrade
        # 0056 follows 0055: its own downgrade (0054, 0055 and 0057 are idempotent: their upgrades run again over
        # what they made and change nothing)
        op.execute('ALTER TABLE video_playables DROP COLUMN facts_digest, DROP COLUMN attempts')
        autovacuum_tuning.downgrade_all()  # 0053 follows 0052
        # 0052 follows 0051: its own downgrade (the check, then the column)
        op.execute('ALTER TABLE users DROP CONSTRAINT ck_users_ui_preferences')
        op.execute('ALTER TABLE users DROP COLUMN ui_preferences')
        # 0051 follows 0050: its own downgrade without the concurrent drop, which cannot run in this transaction
        op.execute(graph_definer.DROP_STATEMENT)
        for table in reversed(graph_tables.TABLES):
            op.execute(f'DROP TABLE {table.name}')
        for statement in (
            *graph_changes.DROP_COLUMN_STATEMENTS,
            *graph_changes.narrow_statements(),
        ):
            op.execute(statement)
        op.execute(f'DROP INDEX {graph_changes.LOCATED_INDEX}')
        library_scan_queue.downgrade_all()  # 0049 follows 0048
        phone_features.downgrade_all()  # 0048 follows 0047
        colour_strengths.downgrade_all()  # 0047 moves the colours to their own table
        motion_clips.downgrade_all()
        sharing.downgrade_all()
        op.execute(moment_search.DROP_STATEMENT)
        for statement in moment_search.INDEXES:
            op.execute(f'DROP INDEX {statement.split()[2]}')
        op.execute(
            'ALTER TABLE membership_state ALTER COLUMN position TYPE numeric USING position::numeric'
        )
        op.execute(
            'ALTER TABLE geo_places DROP COLUMN parent_geonames_id'
        )  # 0043 adds it after 0039
        op.execute('DROP TABLE geo_place_aliases')  # 0044 adds it after 0039
        op.execute('ALTER TABLE photos DROP COLUMN source_version')  # 0045 adds it after 0039
        op.execute(f"UPDATE alembic_version SET version_num = '{INSTALLED}'")
    engine.dispose()


def _position_value(pg: PgDatabase) -> object:
    """``position`` as the driver reads it from a row of the table's own type (no seed row needed)."""
    with psycopg.connect(pg.conninfo('super'), autocommit=True) as conn:
        row = conn.execute(
            'SELECT m.position FROM jsonb_populate_record(NULL::membership_state, '
            '\'{"position": 1.5}\') AS m'
        ).fetchone()
    assert row is not None
    return row[0]


def _album_cursor(position: object) -> str:
    """The cursor the album page's ``position`` sort writes (``library_filter``: ``m.position``, double)."""
    return encode_cursor('position', [encode_value('double', position), 7])


def test_the_catchup_brings_an_installed_database_to_the_fresh_head(
    pg: PgDatabase, pg_own: PgDatabase
) -> None:
    fresh = catalogue(pg)
    _make_installed(pg_own)
    installed = catalogue(pg_own)
    assert installed != fresh  # the simulation took something away
    with psycopg.connect(pg_own.conninfo('super'), autocommit=True) as conn:
        assert conn.execute("SELECT to_regclass('public.album_shares')").fetchone() == (None,)
    assert isinstance(_position_value(pg_own), decimal.Decimal)
    with pytest.raises(TypeError, match='Decimal'):
        _album_cursor(_position_value(pg_own))  # the 500 of an album's second page

    migrate.upgrade(pg_own.settings, super_user=pg_own.server.super_user)

    assert migrate.current(pg_own.settings) == HEAD
    caught_up = catalogue(pg_own)
    for kind in CATALOGUE:
        missing = sorted(set(fresh[kind]) - set(caught_up[kind]), key=repr)
        extra = sorted(set(caught_up[kind]) - set(fresh[kind]), key=repr)
        assert (missing, extra) == ([], []), kind
    migrate.check(pg_own.settings)


def test_the_album_keyset_reads_a_float_position_from_a_migrated_database(pg: PgDatabase) -> None:
    """The column is ``double precision`` by design: the encoder takes JSON scalars and is not taught Decimal."""
    position = _position_value(pg)
    assert type(position) is float
    assert _album_cursor(position)


def test_the_catchup_changes_nothing_on_a_fresh_head(pg: PgDatabase) -> None:
    """Its steps run on a fresh head (the revision's own statements, with ``0041`` already applied)."""
    before = catalogue(pg)
    engine = pg.engine('owner')
    with engine.begin() as conn, Operations.context(MigrationContext.configure(conn)):
        catch_up.upgrade_all()
    engine.dispose()
    assert catalogue(pg) == before
