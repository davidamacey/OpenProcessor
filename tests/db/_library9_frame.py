"""The shared frames of chapter 9's plan tests (``test_library9_plans.py`` for stages 0 to 2,
``test_library9_stage3_plans.py`` for stage 3): the ``planner`` frame built from a module's own
``@seeded`` loaders (``seed_planner`` is the body of a module's recipe, ``planner_frame`` the fixture
body), the ``library_planner`` frame (``seed_library``, ``library_frame``), and the explain helpers. Every
plan runs as the application role (``_app_plan.app_explain``). Each test module gets a fresh database
(``pg`` is module-scoped), so each module registers and seeds only the tables its statements read."""

from __future__ import annotations

import os
import re
import uuid
from collections.abc import Callable, Iterator
from typing import Any

import _library_query_seed as seed
import psycopg
from _app_plan import app_explain, app_plan_with_bodies
from _library_seed import vacuum
from _research_seed import make_project
from fixtures.seed_cache import Seed, seed_handle
from sqlalchemy import ARRAY
from sqlalchemy.dialects import postgresql


SEED_PROJECT = os.environ.get('OP_CH2_SEED_PROJECT', '')
Loader = Callable[[Any, uuid.UUID, int], None]
"""``loader(conn, project, base)`` writes the project's rows, keys above ``base``."""


def seeded_registry() -> tuple[
    list[tuple[str, Loader]], Callable[[str], Callable[[Loader], Loader]]
]:
    """A module's ``(table, loader)`` list and the ``@seeded(table)`` decorator that fills it."""
    loaders: list[tuple[str, Loader]] = []

    def seeded(table: str) -> Callable[[Loader], Loader]:
        def register(loader: Loader) -> Loader:
            loaders.append((table, loader))
            return loader

        return register

    return loaders, seeded


IDENTITIES = (('entities', 'entity_key'), ('photos', 'photo_key'))
"""The identity columns whose keys the loaders write by hand (``base + g``, the foreign keys off)."""


def advance_identities(conn: Any, tables: set[str]) -> None:
    """Move each identity's sequence past the keys the loaders wrote into any loaded table that holds
    the column, so a later fixture of the module's database (a library seeded through the sequence)
    never draws a key a loader already used."""
    for owner, column in IDENTITIES:
        holders = [
            r[0]
            for r in conn.execute(
                'SELECT table_name FROM information_schema.columns WHERE table_schema = %s '
                'AND column_name = %s AND table_name = ANY(%s)',
                ('public', column, sorted(tables | {owner})),
            )
        ]
        highest = ', '.join(
            f'(SELECT max({column}) FROM {table})'  # nosec B608  catalog names
            for table in holders
        )
        found = conn.execute('SELECT pg_get_serial_sequence(%s, %s)', (owner, column)).fetchone()
        assert found is not None
        sequence = found[0]
        conn.execute(
            f'SELECT setval(%s, greatest({highest}, (SELECT last_value FROM {sequence})))',  # nosec B608  catalog names
            (sequence,),
        )


def seed_planner(conn: Any, loaders: list[tuple[str, Loader]]) -> dict[str, str]:
    """The recipe body of the ``planner`` frame: a project beside a neighbour that holds as many rows,
    every seeded table analysed, the planner on its defaults. Returns the handle ``planner_frame`` reads.

    The loaders run under ``session_replication_role = replica``, which fires no foreign-key trigger, and
    a module loads only the tables its statements read: a ledger or state row names a photo no loader
    writes. A recipe over this frame therefore declares no ``defer_foreign_keys``: the keys stay in place
    as before, while re-adding deferred keys validates every row and refuses the frame."""
    project = make_project(conn, f'l9-{uuid.uuid4().hex[:8]}')
    other = make_project(conn, f'l9-{uuid.uuid4().hex[:8]}')
    conn.execute('SET session_replication_role = replica')
    for _table, loader in loaders:
        loader(conn, project, 0)
        loader(conn, other, 1_000_000)
    conn.execute('RESET session_replication_role')
    advance_identities(conn, {table for table, _ in loaders})
    # VACUUM ANALYZE, not ANALYZE alone: an index-only plan needs the visibility map, which
    # autovacuum sets on its own schedule, so a plan read before it ran would differ by the run
    vacuum(conn, *sorted({table for table, _ in loaders}))
    return {'p': str(project)}


def planner_frame(db: Any, seed: Seed) -> Iterator[tuple[Any, dict[str, Any]]]:
    """``(connection, params)`` over a database seeded by ``seed``, a module recipe that returns
    ``seed_planner``'s handle (declared as ``PG_MODULE_OWN_SEED``: the keys are hand-written)."""
    handle = seed_handle(db, seed)
    with psycopg.connect(
        db.conninfo('super'), autocommit=True, cursor_factory=psycopg.ClientCursor
    ) as conn:
        yield conn, {'p': uuid.UUID(handle['p'])}


LIBRARY_TABLES = (
    'photos', 'items', 'item_state', 'photo_state', 'photo_capture', 'photo_places', 'entities',
    'entity_state', 'membership_state', 'entity_edges', 'photo_files', 'photo_provenance',
    'label_operations', 'library_videos', 'media_tracks', 'media_track_points', 'video_playables',
    'photo_search', 'sum_timeline', 'geo_places', 'geo_country_shapes',
)  # fmt: skip
"""The tables ``seed_library`` loads: the ``defer_foreign_keys`` of a recipe that calls it."""


def seed_library(conn: Any) -> dict[str, str]:
    """The recipe body of the ``library_planner`` frame: the query seed's library of 100,000 photos with
    photo sizes spread. Returns the handle ``library_frame`` reads."""
    project = seed.seed_library_query(conn)
    spread_sizes(conn)
    return {'project': str(project)}


def library_frame(db: Any, library: Seed) -> Iterator[tuple[Any, uuid.UUID]]:
    """``(connection, project)``: the harness project of the gate, or the library ``library`` seeds."""
    handle = None if SEED_PROJECT else seed_handle(db, library)
    with psycopg.connect(
        db.conninfo('super'), autocommit=True, cursor_factory=psycopg.ClientCursor
    ) as conn:
        if handle is None:
            row = conn.execute(
                'SELECT id FROM projects WHERE slug = %s', (SEED_PROJECT,)
            ).fetchone()
            assert row, f'OP_CH2_SEED_PROJECT names no project: {SEED_PROJECT}'
            yield conn, row[0]
        else:
            yield conn, uuid.UUID(handle['project'])


def spread_sizes(conn: Any) -> None:
    """Give every photo of the table a file size between 0.2 and 10 MB. The seed writes ten bytes to each
    photo, so a statement that filters on the size would see no photo match and the planner would be told
    so by the statistics; a library's photos differ in size, and its neighbours' do too."""
    conn.execute('UPDATE photos SET size_bytes = 200000 + (photo_key * 7919) % 9800000')
    vacuum(conn, 'photos')


def explain(conn: Any, statement: str, params: dict[str, Any], *, project: uuid.UUID) -> str:
    """The plan as the application role bound to ``project``; a statement that calls a definer function
    (``public.op_...``, whose body reads its index past row security) carries the body's plan too."""
    if 'public.op_' in statement:
        return app_plan_with_bodies(conn, statement, params, project=project)
    rows = app_explain(conn, 'EXPLAIN ' + statement, params, project=project)
    return '\n'.join(r[0] for r in rows.fetchall())


def assert_plan(conn: Any, params: dict[str, Any], statement: str, table: str, index: str) -> None:
    """``index`` is read (``a|b``: either one) and ``table`` is never scanned."""
    found = explain(conn, statement, params, project=params['p'])
    assert any(name in found for name in index.split('|')), f'{index} is not used:\n{found}'
    assert f'Seq Scan on {table}' not in found, found
    assert f'Parallel Seq Scan on {table}' not in found, found


def psycopg_style(statement: Any) -> str:
    """A compiled statement's ``:name`` binds as the driver's ``%(name)s`` style."""
    return re.sub(r'(?<!:):(\w+)', r'%(\1)s', str(statement))


def explain_sql(conn: Any, sql: str, params: dict[str, Any]) -> str:
    plan = app_explain(conn, 'EXPLAIN ' + psycopg_style(sql), params)
    return '\n'.join(r[0] for r in plan.fetchall())


def named(statement: Any) -> str:
    """A SQLAlchemy ``text`` as the driver's ``%(name)s`` style. A bind the statement types as an array
    keeps its type as a cast: the application sends it typed, and an untyped literal of a client-side
    bind leaves ``unnest`` ambiguous."""
    arrays = {
        name: bind.type.compile(dialect=postgresql.dialect())
        for name, bind in statement._bindparams.items()  # the text's declared bind types
        if isinstance(bind.type, ARRAY)
    }

    def typed(match: re.Match[str]) -> str:
        name = match.group(1)
        return f'%({name})s' + (f'::{arrays[name]}' if name in arrays else '')

    return re.sub(r'(?<![:\w]):(\w+)', typed, statement.text)
