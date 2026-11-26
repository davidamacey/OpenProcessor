"""`openprocessor db backup` then `db restore` against a real server (pending the wave run: needs
PostgreSQL 18 and the Docker CLI, because the server's own ``pg_dump`` and ``pg_restore`` run in it).

The argument lists are the ones ``scripts/lib/cli_db.sh`` runs (``tests/installer/test_cli_db.py``
asserts those). The vector tables belong to ``op_vector`` and ``txt`` to ``op_text_owner``, not to
the dumping ``op_owner``: a restore must give every object back to its own owner, and must be one
transaction so a failed restore changes nothing
(https://www.postgresql.org/docs/current/app-pgrestore.html).

Each test runs on its own database (``pg_own``): the marker tables have fixed names, and a restore
rewrites the whole database, so the module's shared ``pg`` would hand the second test the first
one's tables (``DuplicateTable``).
"""

from __future__ import annotations

import subprocess
from typing import TYPE_CHECKING

import psycopg
import pytest

from src.db import roles, vector_ddl


if TYPE_CHECKING:
    from fixtures.postgres import PgDatabase

pytestmark = pytest.mark.db

_TIMEOUT_S = 300
_OWNERS = (
    'SELECT n.nspname, c.relname, pg_get_userbyid(c.relowner) FROM pg_class c '
    'JOIN pg_namespace n ON n.oid = c.relnamespace '
    "WHERE n.nspname IN ('public', 'vec', 'txt') AND c.relkind IN ('r', 'p', 'S', 'v', 'm') "
    'ORDER BY 1, 2'
)
_SCHEMA_OWNERS = (
    'SELECT nspname, pg_get_userbyid(nspowner) FROM pg_namespace '
    "WHERE nspname IN ('public', 'vec', 'txt') ORDER BY 1"
)


def _in_server(pg: PgDatabase, argv: list[str], stdin: bytes | None = None) -> bytes:
    """Run a client tool of the server's own container, over its local socket (trusted, as in the
    compose service), and return what it wrote to stdout."""
    found = subprocess.run(  # nosec B603 B607  fixed argv, the Docker CLI of the test host
        ['docker', 'ps', '-q', '--filter', f'publish={pg.server.port}'],
        capture_output=True,
        text=True,
        timeout=60,
        check=True,
    ).stdout.split()
    assert len(found) == 1, f'no single container publishes port {pg.server.port}: {found}'
    done = subprocess.run(  # nosec B603 B607  fixed argv, the Docker CLI of the test host
        ['docker', 'exec', '-i', found[0], *argv],
        input=stdin,
        capture_output=True,
        timeout=_TIMEOUT_S,
        check=False,
    )
    if done.returncode != 0:
        raise subprocess.CalledProcessError(
            done.returncode, argv, done.stdout, done.stderr.decode(errors='replace')
        )
    return done.stdout


def _dump(pg: PgDatabase) -> bytes:
    return _in_server(pg, ['pg_dump', '-U', pg.settings.owner_user, '-d', pg.settings.name, '-Fc'])


def _restore(pg: PgDatabase, dump: bytes) -> None:
    _in_server(
        pg,
        [
            'pg_restore',
            '-U',
            pg.server.super_user,
            '--single-transaction',
            '--clean',
            '--if-exists',
            '-d',
            pg.settings.name,
        ],
        stdin=dump,
    )


def _make_marker_tables(pg: PgDatabase) -> None:
    """A vec table made by op_vector with rows, a vector-space table, and a txt row, so the dump
    holds objects of all three owners."""
    with psycopg.connect(pg.conninfo('vector'), autocommit=True) as vector:
        for statement in vector_ddl.create_statements(
            5, 'item', 'marker_space', 8, app_role=pg.settings.app_user
        ):
            vector.execute(statement)
        vector.execute('CREATE TABLE vec.marker (n int)')
        vector.execute('INSERT INTO vec.marker SELECT generate_series(1, 5)')
    with psycopg.connect(pg.conninfo('owner'), autocommit=True) as owner:
        owner.execute('CREATE TABLE public.marker (n int)')
        owner.execute('INSERT INTO public.marker SELECT generate_series(1, 3)')
        owner.execute(f'SET ROLE {roles.TEXT_OWNER}')
        owner.execute('CREATE TABLE txt.marker (n int)')
        owner.execute('INSERT INTO txt.marker SELECT generate_series(1, 4)')


def _state(pg: PgDatabase) -> dict[str, object]:
    with psycopg.connect(pg.conninfo('super'), autocommit=True) as conn:
        return {
            'owners': conn.execute(_OWNERS).fetchall(),
            'schemas': conn.execute(_SCHEMA_OWNERS).fetchall(),
            'extensions': conn.execute('SELECT extname FROM pg_extension ORDER BY 1').fetchall(),
            'vec_rows': conn.execute('SELECT count(*) FROM vec.marker').fetchone(),
            'public_rows': conn.execute('SELECT count(*) FROM public.marker').fetchone(),
            'txt_rows': conn.execute('SELECT count(*) FROM txt.marker').fetchone(),
        }


def test_a_restore_gives_every_object_back_to_its_own_owner(pg_own: PgDatabase) -> None:
    pg = pg_own
    _make_marker_tables(pg)
    before = _state(pg)
    owners = {(schema, name): owner for schema, name, owner in before['owners']}  # type: ignore[attr-defined]
    assert owners[('vec', 'marker')] == vector_ddl.OWNER_ROLE
    assert owners[('txt', 'marker')] == roles.TEXT_OWNER
    assert owners[('public', 'marker')] == pg.settings.owner_user
    dump = _dump(pg)
    with psycopg.connect(pg.conninfo('super'), autocommit=True) as conn:
        conn.execute('DELETE FROM vec.marker')
        conn.execute('INSERT INTO public.marker VALUES (99)')
    _restore(pg, dump)
    assert _state(pg) == before


def test_a_failed_restore_leaves_the_database_as_it_was(pg_own: PgDatabase) -> None:
    """A view the dump does not know depends on a table the restore drops: the drop fails, and with
    ``--single-transaction`` nothing else the restore did (the copies, the recreated tables) stays."""
    pg = pg_own
    _make_marker_tables(pg)
    dump = _dump(pg)
    with psycopg.connect(pg.conninfo('super'), autocommit=True) as conn:
        conn.execute('CREATE VIEW public.marker_view AS SELECT n FROM vec.marker')
        conn.execute('INSERT INTO vec.marker VALUES (99)')
    before = _state(pg)
    with pytest.raises(subprocess.CalledProcessError):
        _restore(pg, dump)
    assert _state(pg) == before
    with psycopg.connect(pg.conninfo('super'), autocommit=True) as conn:
        assert conn.execute('SELECT count(*) FROM public.marker_view').fetchone() == (6,)
