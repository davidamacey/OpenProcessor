"""The seed cache keeps the isolation of the db tier (plan sections 4 and 8; pending the wave smoke).

Every test runs on a PostgreSQL of its own (``scratch``), so a planted orphan, a tampered base or a
crash cannot reach another module's seed. The recipes here are small; their numbers are 1,000 rows and a
100,000-row library. Each test names how it was seen red in the smoke:

1. two copies are independent (point copy B at copy A);
2. the cached seed refuses connections (leave out ``ALLOW_CONNECTIONS false``);
3. a copy plans like the original (``DELETE FROM pg_statistic`` on the copy);
4. deferred foreign keys are checked, both ways (leave out the re-adding of the keys);
5. concurrent lookups build once (take the exclusive lock out of ``_copy_into``);
6. a stale base is caught (skip the fingerprint check of an existing base);
7. an orphan is swept (skip ``_sweep``);
8. a crash is detected (skip ``_boot_check``);
9. a layered seed starts from its parent's rows and builds the parent once (create the build from the base);
10. a layered entry is as old as its parent and goes with it (insert ``now()`` as its age).
"""

from __future__ import annotations

import itertools
import threading
import time
import uuid
from typing import TYPE_CHECKING, Any

import psycopg
import psycopg.errors
import pytest
from _plan_seed import library
from _research_seed import make_project
from _site_plan import explain
from fixtures import postgres, seed_cache, seed_policy
from fixtures.containers import on_loopback
from fixtures.postgres import PgServer
from fixtures.seed_cache import Seed, SeedBuildError

from scripts.db import migrate


if TYPE_CHECKING:
    from collections.abc import Iterator
    from pathlib import Path


pytestmark = pytest.mark.db

ROWS = 1_000
BUILDS: list[str] = []
"""One entry per run of a recipe of this file: how many times a seed was built."""
_COUNTER = itertools.count()


class Scratch:
    """A server of this module's own, its migrated template, and caches on it."""

    def __init__(self, server: PgServer, template: str, secrets: Path) -> None:
        self.server, self.template, self.secrets = server, template, secrets

    def cache(self, *, own_base: bool = False) -> postgres._SeedHost:
        """A cache as a new process would make one; ``own_base`` migrates the base as a seed server does."""
        choice = seed_cache.CacheChoice(
            self.url if own_base else None, 'scratch', 'image-scratch' if own_base else ''
        )
        return postgres.build_seed_host(
            self.server, self.template, self.secrets, choice, run_id=uuid.uuid4().hex[:8]
        )

    @property
    def url(self) -> str:
        s = self.server
        return f'postgresql://{s.super_user}:{s.super_password}@{s.host}:{s.port}/postgres'

    def copy(self, host: postgres._SeedHost, seed: Seed) -> tuple[str, dict[str, Any]]:
        name = seed_policy.copy_name(host.cache._s.run_id, 'tst', next(_COUNTER))
        return name, host.cache.copy_into(seed, name).handle

    def connect(self, database: str) -> psycopg.Connection[Any]:
        return psycopg.connect(self.server.conninfo(database), autocommit=True)

    def names(self, like: str) -> list[str]:
        with self.connect('postgres') as conn:
            return [
                r[0]
                for r in conn.execute(
                    'SELECT datname FROM pg_database WHERE datname LIKE %s ORDER BY 1', (like,)
                ).fetchall()
            ]

    def entries(self, recipe_id: str) -> list[str]:
        with self.connect(seed_policy.REGISTRY_DB) as conn:
            return [
                r[0]
                for r in conn.execute(
                    'SELECT db_name FROM seed_cache_entries WHERE recipe_id = %s', (recipe_id,)
                ).fetchall()
            ]

    def drop(self, name: str) -> None:
        with self.connect('postgres') as conn:
            conn.execute(
                postgres.sql.SQL('DROP DATABASE IF EXISTS {} WITH (FORCE)').format(
                    postgres.sql.Identifier(name)
                )
            )


def _migrated_template(server: PgServer, secrets: Path) -> str:
    template = f'scratch_template_{uuid.uuid4().hex[:6]}'
    postgres._run_as_super(
        server, postgres.sql.SQL('CREATE DATABASE {}').format(postgres.sql.Identifier(template))
    )
    migrate.upgrade(postgres._settings_for(server, template, secrets), super_user=server.super_user)
    return template


@pytest.fixture(scope='module')
def scratch(tmp_path_factory: pytest.TempPathFactory) -> Iterator[Scratch]:
    holder = postgres._ContainerHolder()
    holder.start()
    if holder.server is None:
        raise postgres.DatabaseUnavailable(holder.error or 'no PostgreSQL available')
    secrets = tmp_path_factory.mktemp('scratch-secrets')
    try:
        yield Scratch(holder.server, _migrated_template(holder.server, secrets), secrets)
    finally:
        holder.stop()


# --- the recipes ------------------------------------------------------------------------------------


def _thousand_rows_named(conn: psycopg.Connection[Any], tag: str) -> dict[str, Any]:
    BUILDS.append(tag)
    conn.execute('CREATE TABLE seed_rows (n int PRIMARY KEY)')
    conn.execute('INSERT INTO seed_rows SELECT g FROM generate_series(1, %s) g', (ROWS,))
    return {'rows': ROWS}


def _thousand_rows(conn: psycopg.Connection[Any]) -> dict[str, Any]:
    return _thousand_rows_named(conn, 'thousand')


LEFT_OPEN: list[psycopg.Connection[Any]] = []
"""The sessions ``_rows_and_a_session_left_open`` leaves on its build database, closed by its test."""


def _rows_and_a_session_left_open(conn: psycopg.Connection[Any]) -> dict[str, Any]:
    """A recipe whose process keeps a second connection on the build, as an undisposed pooled engine does."""
    info = conn.info
    LEFT_OPEN.append(
        psycopg.connect(
            host=info.host,
            port=info.port,
            user=info.user,
            password=info.password,
            dbname=info.dbname,
        )
    )
    return _thousand_rows_named(conn, 'left-open')


def _jit_of_the_session(conn: psycopg.Connection[Any]) -> dict[str, Any]:
    row = conn.execute('SHOW jit').fetchone()
    return {'jit': row[0] if row else None}


def _count(scratch: Scratch, database: str) -> int:
    with scratch.connect(database) as conn:
        row = conn.execute('SELECT count(*) FROM seed_rows').fetchone()
    assert row is not None
    return int(row[0])


def _library_plan(conn: psycopg.Connection[Any]) -> dict[str, Any]:
    """A library of 100,000 photos, analysed, and the plan of one index read, taken on the build database."""
    project = make_project(conn, f'sc-{uuid.uuid4().hex[:8]}')
    library(conn, project)
    for table in ('photos', 'items', 'item_state'):
        conn.execute(f'VACUUM ANALYZE {table}')
    return {
        'project': str(project),
        'plan': explain(
            conn,
            'SELECT photo_key FROM photos WHERE project_id = %(project)s AND photo_key > 99000 '
            'ORDER BY photo_key LIMIT 5',
            {'project': str(project)},
            project=str(project),
        ),
    }


def _item_without_photo(conn: psycopg.Connection[Any]) -> dict[str, Any]:
    project = make_project(conn, f'fk-{uuid.uuid4().hex[:8]}')
    conn.execute(
        'INSERT INTO items (project_id, photo_key, crop_id) VALUES (%s, 987654321, gen_random_uuid())',
        (project,),
    )
    return {'project': str(project)}


def _delete_a_referenced_photo(conn: psycopg.Connection[Any]) -> dict[str, Any]:
    project = make_project(conn, f'fk-{uuid.uuid4().hex[:8]}')
    library(conn, project, rows=10)
    conn.execute(
        'DELETE FROM photos WHERE project_id = %s AND photo_key = '
        '(SELECT min(photo_key) FROM photos WHERE project_id = %s)',
        (project, project),
    )
    return {'project': str(project)}


FOREIGN_KEY_TABLES = ('photos', 'items', 'item_state')


# --- 1 to 8 -----------------------------------------------------------------------------------------


def test_two_copies_are_independent(scratch: Scratch) -> None:
    host = scratch.cache()
    seed = Seed(_thousand_rows)
    a, handle = scratch.copy(host, seed)
    b, _ = scratch.copy(host, seed)
    try:
        assert handle == {'rows': ROWS}
        with scratch.connect(a) as conn:
            conn.execute('INSERT INTO seed_rows VALUES (-1)')
        assert _count(scratch, a) == ROWS + 1
        assert _count(scratch, b) == ROWS
        c, _ = scratch.copy(host, seed)
        try:
            assert _count(scratch, c) == ROWS
        finally:
            scratch.drop(c)
    finally:
        scratch.drop(a)
        scratch.drop(b)


def test_the_cached_seed_refuses_connections(scratch: Scratch) -> None:
    host = scratch.cache()
    seed = Seed(_thousand_rows)
    name, _ = scratch.copy(host, seed)
    try:
        [cached] = [n for n in scratch.entries(seed.recipe_id) if n.startswith('op_seed_')]
        with pytest.raises(psycopg.OperationalError):
            psycopg.connect(scratch.server.conninfo(cached)).close()
        with scratch.connect('postgres') as conn:
            flags = conn.execute(
                'SELECT datallowconn, datistemplate FROM pg_database WHERE datname = %s', (cached,)
            ).fetchone()
        assert flags == (False, True)
    finally:
        scratch.drop(name)


def test_a_session_the_recipe_left_on_its_build_does_not_stop_the_seed(scratch: Scratch) -> None:
    """Renaming the build and copying it refuse a database with another session on it (SQLSTATE 55006); the
    session a recipe left is its own, so the build ends it and the seed is cached and copied."""
    host = scratch.cache()
    seed = Seed(_rows_and_a_session_left_open)
    try:
        name, handle = scratch.copy(host, seed)
    finally:
        for left in LEFT_OPEN:
            left.close()
        LEFT_OPEN.clear()
    try:
        assert handle == {'rows': ROWS}
        assert _count(scratch, name) == ROWS
        assert scratch.entries(seed.recipe_id)
    finally:
        scratch.drop(name)


def test_a_recipe_writes_with_jit_off(scratch: Scratch) -> None:
    """As the product's writers do (``src/db/roles.py``): with JIT on, a function called once per row compiled
    again on every row and the plate text seeds ran past every time limit."""
    name, handle = scratch.copy(scratch.cache(), Seed(_jit_of_the_session))
    try:
        assert handle == {'jit': 'off'}
    finally:
        scratch.drop(name)


def test_a_copy_plans_like_the_original(scratch: Scratch) -> None:
    host = scratch.cache()
    name, handle = scratch.copy(host, Seed(_library_plan))
    try:
        with scratch.connect(name) as conn:
            on_the_copy = explain(
                conn,
                'SELECT photo_key FROM photos WHERE project_id = %(project)s AND photo_key > 99000 '
                'ORDER BY photo_key LIMIT 5',
                {'project': handle['project']},
                project=handle['project'],
            )
        assert on_the_copy == handle['plan']
        assert 'Index' in on_the_copy
    finally:
        scratch.drop(name)


@pytest.mark.parametrize('recipe', [_item_without_photo, _delete_a_referenced_photo])
def test_deferred_foreign_keys_are_checked_both_ways_and_a_failed_build_leaves_nothing(
    scratch: Scratch, recipe: Any
) -> None:
    host = scratch.cache()
    seed = Seed(recipe, defer_foreign_keys=FOREIGN_KEY_TABLES)
    with pytest.raises((psycopg.errors.ForeignKeyViolation, SeedBuildError)):
        scratch.copy(host, seed)
    assert scratch.entries(seed.recipe_id) == []
    assert not scratch.names('op_seed\\_%\\_build\\_%')


def test_a_foreign_key_that_was_there_is_there_after_a_good_build(scratch: Scratch) -> None:
    host = scratch.cache()
    seed = Seed(_library_plan, defer_foreign_keys=FOREIGN_KEY_TABLES)
    with scratch.connect(scratch.template) as conn:
        before = conn.execute("SELECT count(*) FROM pg_constraint WHERE contype = 'f'").fetchone()
    name, _ = scratch.copy(host, seed)
    try:
        with scratch.connect(name) as conn:
            after = conn.execute(
                "SELECT count(*) FROM pg_constraint WHERE contype = 'f'"
            ).fetchone()
        assert after == before
    finally:
        scratch.drop(name)


def test_concurrent_lookups_build_once(scratch: Scratch) -> None:
    seed = Seed(_slow_rows)
    BUILDS.clear()
    results: list[tuple[str, dict[str, Any]]] = []
    errors: list[BaseException] = []

    def ask() -> None:
        try:
            results.append(scratch.copy(scratch.cache(), seed))
        except BaseException as exc:  # reported by the main thread
            errors.append(exc)

    threads = [threading.Thread(target=ask) for _ in range(2)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(timeout=seed_policy.LOCK_DEADLINE_S)
    try:
        assert errors == []
        assert BUILDS == ['slow']
        assert len(results) == 2
        assert all(handle == {'rows': ROWS} for _name, handle in results)
        assert len({name for name, _ in results}) == 2
    finally:
        for name, _ in results:
            scratch.drop(name)


def _slow_rows(conn: psycopg.Connection[Any]) -> dict[str, Any]:
    """Slow enough that the second asker is waiting on the lock while the first builds."""
    time.sleep(2)
    return _thousand_rows_named(conn, 'slow')


def test_a_base_that_differs_from_this_runs_template_is_not_used(scratch: Scratch) -> None:
    seed = Seed(_thousand_rows_for_a_stale_base)
    BUILDS.clear()
    name, _ = scratch.copy(scratch.cache(), seed)
    scratch.drop(name)
    assert BUILDS == ['stale']
    [base] = scratch.names('op_seed\\_base\\_%')
    with scratch.connect(base) as conn:
        conn.execute('CREATE FUNCTION tampered() RETURNS int LANGUAGE sql AS $$ SELECT 1 $$')

    again, _ = scratch.copy(scratch.cache(), seed)  # a new process: it checks the base it finds
    try:
        assert BUILDS == ['stale', 'stale']  # the seed on the drifted base was not reused
        with scratch.connect(again) as conn:
            assert (
                conn.execute("SELECT 1 FROM pg_proc WHERE proname = 'tampered'").fetchone() is None
            )
    finally:
        scratch.drop(again)


def _thousand_rows_for_a_stale_base(conn: psycopg.Connection[Any]) -> dict[str, Any]:
    return _thousand_rows_named(conn, 'stale')


def test_an_orphan_of_a_dead_run_and_an_old_build_are_swept_on_first_use(scratch: Scratch) -> None:
    dead_copy = 'op_seed_copy_deadbeef_gw0_1'
    old_build = f'op_seed_{"a" * 20}_build_{int(time.time()) - 3600}'
    recent_build = f'op_seed_{"b" * 20}_build_{int(time.time())}'
    for name in (dead_copy, old_build, recent_build):
        postgres._run_as_super(
            scratch.server,
            postgres.sql.SQL('CREATE DATABASE {}').format(postgres.sql.Identifier(name)),
        )
    try:
        name, _ = scratch.copy(scratch.cache(), Seed(_thousand_rows_for_a_sweep))
        scratch.drop(name)
        remaining = scratch.names('op_seed\\_%')
        assert dead_copy not in remaining
        assert old_build not in remaining
        assert recent_build in remaining  # a build in progress is not touched
    finally:
        scratch.drop(recent_build)


def _ten_rows_more(conn: psycopg.Connection[Any], parent: Any) -> dict[str, Any]:
    BUILDS.append('layer')
    conn.execute(
        'INSERT INTO seed_rows SELECT g FROM generate_series(%s, %s) g', (ROWS + 1, ROWS + 10)
    )
    return {**parent, 'layer': 10}


def _layered_pair() -> tuple[Seed, Seed]:
    parent = Seed(_thousand_rows_named_world)
    return parent, Seed(_ten_rows_more, on=parent)


def _thousand_rows_named_world(conn: psycopg.Connection[Any]) -> dict[str, Any]:
    return _thousand_rows_named(conn, 'world')


def test_a_layered_seed_starts_from_its_parents_rows_and_builds_the_parent_once(
    scratch: Scratch,
) -> None:
    parent, child = _layered_pair()
    host = scratch.cache()
    BUILDS.clear()
    first, handle = scratch.copy(host, child)
    second, _ = scratch.copy(host, child)
    plain, plain_handle = scratch.copy(
        scratch.cache(), parent
    )  # a later process asks for the parent
    try:
        assert BUILDS == ['world', 'layer']
        assert handle == {'rows': ROWS, 'layer': 10}
        assert plain_handle == {'rows': ROWS}
        assert (_count(scratch, first), _count(scratch, second)) == (ROWS + 10, ROWS + 10)
        assert _count(scratch, plain) == ROWS  # the parent's copies never see the child's rows
        [child_entry] = scratch.entries(child.recipe_id)
        [parent_entry] = scratch.entries(parent.recipe_id)
        with scratch.connect(seed_policy.REGISTRY_DB) as conn:
            row = conn.execute(
                'SELECT c.parent_db, c.built_at = p.built_at FROM seed_cache_entries c, '
                'seed_cache_entries p WHERE c.db_name = %s AND p.db_name = %s',
                (child_entry, parent_entry),
            ).fetchone()
        assert row == (parent_entry, True)
    finally:
        for name in (first, second, plain):
            scratch.drop(name)


def test_a_layered_entry_is_as_old_as_its_parent_and_goes_with_it(scratch: Scratch) -> None:
    parent, child = _layered_pair()
    host = scratch.cache()
    name, _ = scratch.copy(host, child)
    scratch.drop(name)
    [parent_entry] = scratch.entries(parent.recipe_id)
    [child_entry] = scratch.entries(child.recipe_id)
    with scratch.connect(seed_policy.REGISTRY_DB) as conn:
        conn.execute(
            "UPDATE seed_cache_entries SET built_at = now() - interval '7 hours' WHERE db_name = %s",
            (parent_entry,),
        )
    host.cache.evict()
    assert scratch.entries(parent.recipe_id) == []
    assert (
        scratch.entries(child.recipe_id) == []
    )  # younger rows of its own, but built on the parent's
    assert not {parent_entry, child_entry} & set(scratch.names('op_seed\\_%'))
    BUILDS.clear()
    again, _ = scratch.copy(host, child)  # asked for again, both are built again
    scratch.drop(again)
    assert BUILDS == ['world', 'layer']


def _thousand_rows_for_a_sweep(conn: psycopg.Connection[Any]) -> dict[str, Any]:
    return _thousand_rows_named(conn, 'sweep')


def test_a_server_that_crashed_loses_every_entry(scratch: Scratch, tmp_path: Path) -> None:
    """A scratch container whose data is not on tmpfs (a restart would erase that), stopped with
    ``pg_ctl stop -m immediate`` and started again: PostgreSQL resets its statistics after an unclean
    shutdown, which is the signal (https://www.postgresql.org/docs/18/monitoring-stats.html)."""
    from testcontainers.community.postgres import PostgresContainer

    container = PostgresContainer(
        postgres.ensure_postgres_image(),
        username='op_super',
        password=postgres._PASSWORDS['super'],
        dbname='postgres',
        driver=None,
        shm_size=postgres.SHM_SIZE,
    ).with_command(postgres.SERVER_COMMAND)
    on_loopback(container, 5432)
    container.start()
    try:
        server = _server_of(container)
        secrets = tmp_path / 'crash-secrets'
        secrets.mkdir()
        template = _migrated_template(server, secrets)
        crash = Scratch(server, template, secrets)
        seed = Seed(_thousand_rows_for_a_crash)
        BUILDS.clear()
        name, _ = crash.copy(crash.cache(), seed)
        crash.drop(name)
        assert crash.entries(seed.recipe_id)

        docker = container.get_wrapped_container()
        docker.exec_run(['sh', '-c', 'pg_ctl stop -m immediate -D "$PGDATA"'], user='postgres')
        docker.wait(timeout=60)
        docker.start()
        server = _server_of(container, wait=True)
        crashed = Scratch(server, template, secrets)

        name, _ = crashed.copy(crashed.cache(), seed)  # the first use after the restart
        crashed.drop(name)
        with crashed.connect(seed_policy.REGISTRY_DB) as conn:
            recovered = conn.execute(
                'SELECT recovered FROM seed_server_boots ORDER BY postmaster_start DESC LIMIT 1'
            ).fetchone()
        assert recovered == (True,)
        assert BUILDS.count('crash') == 2  # the entry was dropped, so the seed was built again
    finally:
        container.stop()


def _thousand_rows_for_a_crash(conn: psycopg.Connection[Any]) -> dict[str, Any]:
    return _thousand_rows_named(conn, 'crash')


def _server_of(container: Any, *, wait: bool = False) -> PgServer:
    """The container's server; after a restart Docker may have published another port."""
    docker = container.get_wrapped_container()
    deadline = time.monotonic() + 60
    while True:
        docker.reload()
        ports = docker.attrs['NetworkSettings']['Ports'].get('5432/tcp')
        if ports:
            server = PgServer(
                '127.0.0.1',
                int(ports[0]['HostPort']),
                'op_super',
                postgres._PASSWORDS['super'],
                container=container,
            )
            try:
                psycopg.connect(server.conninfo()).close()
            except psycopg.OperationalError:
                pass
            else:
                return server
        if not wait or time.monotonic() > deadline:
            msg = 'the scratch PostgreSQL did not come up'
            raise postgres.DatabaseUnavailable(msg)
        time.sleep(1)
