"""Seeded test databases, built once and copied (plan ``docs/design/db_test_speed_plan.md``, 5.3).

A plan test module declares its seed as a recipe (a function of one superuser connection that writes rows
and returns the handle the tests read) and ``PG_SEED = Seed(recipe, ...)``. The first run builds the seed
into a template database, marked read-only; every module (and every later run, on the seed server) gets a
copy with ``CREATE DATABASE ... TEMPLATE`` (https://www.postgresql.org/docs/18/sql-createdatabase.html).
A copy is the module's own database, so no module sees another's rows. An entry is used only while
everything it was built from is unchanged (the base key, the recorded files, an age limit); the rules that
need no database are in ``seed_policy``, the recording of files is in ``seed_recorder``.

Prior art: pytest-postgresql's ``DatabaseJanitor`` fills a template database from a ``load`` callable,
per session. It keeps nothing between runs and has no key per recipe, which this needs, so the cache is
custom.
"""

from __future__ import annotations

import hashlib
import inspect
import json
import os
import subprocess
import time
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any, Protocol

import psycopg
import psycopg.errors
from fixtures import seed_policy as policy
from fixtures.seed_janitor import CacheJanitor, raw, scalar, seed_lock_name
from fixtures.seed_recorder import FileRecord, Recorder, files_hash, files_unchanged
from psycopg import sql
from psycopg.types.json import Jsonb


if TYPE_CHECKING:
    from collections.abc import Callable, Mapping, Sequence
    from datetime import datetime, timedelta
    from types import ModuleType

SERVER_URL_ENV = 'OP_TEST_SEED_SERVER_URL'
GATE_ENVS = ('OP_CH2_SEED_DATABASE', 'OP_CH2_SEED_PROJECT')
DEFAULT_CACHE_GB = 110.0
"""1.25 times the working set of one run after plan 27's lane D2 (about 86 GiB: 105 seeds, the identical
worlds built once). Never below 1.25 times the working set: every full run touches every seed once, so a cap
under it gives a 0% hit rate (``db_test_speed_plan.md`` 5.3, "Eviction"). Before D2 is merged the working
set is about 118 GiB and a run needs ``OP_TEST_SEED_CACHE_GB=150``. The wave run's size log
(``OP_TEST_DB_SIZE_LOG``) is the number to set it from."""
COPY_STRATEGY = 'FILE_COPY'
"""The copy on a run's own server. ``FILE_COPY`` forces two checkpoints per copy, ``WAL_LOG`` writes the whole
seed to the WAL (https://www.postgresql.org/docs/18/sql-createdatabase.html: ``FILE_COPY`` "forces the system to
perform a checkpoint both before and after the creation of the new database. In some situations, this may have
a noticeable negative impact on overall system performance"). On a per-worker server (data and WAL in RAM, no
fsync, one worker) a checkpoint costs little and ``FILE_COPY`` measured faster."""
PERSISTENT_COPY_STRATEGY = 'WAL_LOG'
"""The copy on the seed server, which is durable, on disk and shared by every worker: there each ``FILE_COPY``
checkpoint flushed and synced the dirty pages of every builder, and the next change of each page then logged a
full page again. The round of 13 Dec (twelve workers) logged 406 checkpoints in 58 minutes, 300 of them forced at
once (``immediate force wait``, 144 with the ``flush-all`` that only a ``FILE_COPY`` asks for), and 153 seed
setups ran past the test timeout. A ``DROP DATABASE`` still forces one (``dropdb``)."""
STRATEGIES = frozenset({'FILE_COPY', 'WAL_LOG'})
SEED_CONTAINER = 'op-test-seed-seed-pg-1'
"""Compose's own name for the one replica of ``seed-pg`` under the project ``op-test-seed`` (no container_name, D-54)."""
_DOCKER_TIMEOUT_S = 30
_END_SESSION_WAIT_MS = 5_000
_PROBE_TIMEOUT_S = 3
_PARENT_TRIES = 3

_FOREIGN_KEYS = (
    'SELECT n.nspname, r.relname, c.conname, pg_get_constraintdef(c.oid) FROM pg_constraint c '
    'JOIN pg_class r ON r.oid = c.conrelid JOIN pg_namespace n ON n.oid = r.relnamespace '
    "WHERE c.contype = 'f' AND c.conparentid = 0 "
    'AND (c.conrelid::regclass::text = ANY(%(t)s) OR c.confrelid::regclass::text = ANY(%(t)s)) '
    'ORDER BY 1, 2, 3'
)
_FOREIGN_KEY_COUNT = (
    "SELECT count(*) FROM pg_constraint c WHERE c.contype = 'f' "
    'AND (c.conrelid::regclass::text = ANY(%(t)s) OR c.confrelid::regclass::text = ANY(%(t)s))'
)


class SeedBuildError(RuntimeError):
    """A seed could not be built; nothing was cached."""


class BaseNotReproducibleError(RuntimeError):
    """A freshly migrated base differs from this run's template: the fingerprint holds something random."""


class _ParentGoneError(RuntimeError):
    """The parent of a layered seed was evicted between the moment it was found and the moment it was copied."""


@dataclass
class CopyTiming:
    """Where the seconds of one ``copy_into`` went: building seeds (the parents' too) and copying the entry."""

    hit: bool = True
    """No seed was built for this copy."""
    build_s: float = 0.0
    copy_s: float = 0.0


@dataclass(frozen=True)
class Copied:
    """What ``SeedCache.copy_into`` hands back: the seed's handle and the timing of the copy."""

    handle: dict[str, Any]
    timing: CopyTiming


@dataclass(frozen=True)
class Seed:
    """A module's seed: the recipe, and the tables whose foreign keys are dropped while it runs.

    The recipe takes one autocommit superuser connection (``ClientCursor``) on the database being built,
    writes only rows of that database, and returns a non-empty JSON-serialisable dict, the handle. The
    foreign keys of the named tables (and of the tables that reference them) are saved before it runs and
    added again, validated, after it (https://www.postgresql.org/docs/18/populate.html).

    ``on`` makes a layered seed: the build starts from the cached database of the parent seed (built or
    found first, under the parent's own lock) instead of from the migrated base, and the recipe takes the
    parent's handle as a second argument, ``recipe(conn, parent_handle)``. The shared world is then built
    once and each module adds only its own rows. The parent's database name is part of the child's key, so a
    parent that is built again (its files changed) makes every child stale; a child is as old as its parent
    (``built_at`` is the parent's), so it is never used past the age limit of the rows under it; and a child
    is dropped with its parent. ``defer_foreign_keys`` names the child's own tables: the parent's keys are
    back in place when the child's recipe starts."""

    recipe: Callable[..., Mapping[str, Any]]
    defer_foreign_keys: tuple[str, ...] = ()
    on: Seed | None = None

    def __post_init__(self) -> None:
        arguments = (None, None) if self.on is not None else (None,)
        try:
            inspect.signature(self.recipe).bind(*arguments)
        except TypeError as exc:
            kind = (
                'a layered recipe takes (conn, parent_handle)'
                if self.on
                else 'a recipe takes (conn)'
            )
            msg = f'{self.recipe_id}: {kind}: {exc}'
            raise TypeError(msg) from exc

    @property
    def recipe_id(self) -> str:
        return f'{self.recipe.__module__}:{self.recipe.__qualname__}'

    def chain(self) -> tuple[Seed, ...]:
        """The seeds this one stands on, root first, itself last."""
        return (*(self.on.chain() if self.on else ()), self)


def cache_off() -> bool:
    """The chapter 2 gate's variables are set: it reads its own database and project, never the cache."""
    return any(os.environ.get(name) for name in GATE_ENVS)


def declared_seed(module: ModuleType, attribute: str) -> Seed | None:
    seed = getattr(module, attribute, None)
    if seed is not None and not isinstance(seed, Seed):
        msg = f'{module.__name__}.{attribute} must be a Seed, got {type(seed).__name__}'
        raise TypeError(msg)
    return seed


def fingerprint_parts(conn: psycopg.Connection[Any]) -> dict[str, str]:
    """The catalog fingerprint of a migrated database, as named parts (``policy.combine_parts`` joins them).

    It reads the base's own definitions, so it covers what comes from outside the migration folder: model
    constants, ``.sql`` files and the rows ``post_upgrade`` writes. Rows are hashed without ``uuid`` and
    time columns."""
    parts: dict[str, str] = {}
    for name, query in policy.STRUCTURE_QUERIES:
        rows = conn.execute(raw(query)).fetchall()
        parts[name] = hashlib.sha256(json.dumps(rows, default=str).encode()).hexdigest()
    columns: dict[str, list[tuple[str, str]]] = defaultdict(list)
    for table, column, type_name in conn.execute(raw(policy.TABLE_COLUMNS_QUERY)).fetchall():
        columns[table].append((column, type_name))
    for table, cols in columns.items():
        row = conn.execute(raw(policy.row_hash_sql(table, cols))).fetchone()
        parts[f'rows:{table}'] = str(row[0] if row else '')
    return parts


RECIPE_OPTIONS = '-c jit=off'
"""The session a recipe writes in has JIT off, as the product's writers do: the application role
(``APP_ROLE_SETTINGS`` in ``src/db/roles.py``) and the migrations that write a row through a function per row
(``schema_0058``, ``schema_0081``). A recipe is the superuser, with the server's ``jit = on``, and a statement
whose estimate crosses ``jit_above_cost`` compiles again on every call of a function it calls once per row
(https://www.postgresql.org/docs/18/jit-decision.html): ``txt.deletion_keys`` of a generated or loaded column
took 16 ms a call with JIT and 0.2 ms without it (seed server, 13 Dec), and the plate text and privacy seeds
ran past every time limit. JIT changes no row and no plan, only the time to run one."""


def recipe_connection(conninfo: str) -> psycopg.Connection[Any]:
    """The connection a recipe gets: autocommit, ``ClientCursor``, JIT off (``RECIPE_OPTIONS``)."""
    return psycopg.connect(
        conninfo, autocommit=True, cursor_factory=psycopg.ClientCursor, options=RECIPE_OPTIONS
    )


def _foreign_key_count(conn: psycopg.Connection[Any], tables: Sequence[str]) -> int:
    row = conn.execute(raw(_FOREIGN_KEY_COUNT), {'t': list(tables)}).fetchone()
    return int(row[0]) if row else 0


def run_recipe(
    conn: psycopg.Connection[Any], seed: Seed, parent_handle: Mapping[str, Any] | None = None
) -> tuple[dict[str, Any], list[FileRecord]]:
    """Run the recipe on ``conn`` with its foreign keys deferred; return its handle and the files it used.

    A layered seed (``Seed.on``) is given its parent's handle, which the caller read from the parent's entry.

    The keys come back with their own names and definitions (``DEFERRABLE`` and ``NOT ENFORCED`` kept),
    validated against every row, so a recipe that breaks a reference, in either direction, fails here and
    nothing is cached. Only keys with ``conparentid = 0`` are handled: a partition's cloned key cannot be
    dropped alone."""
    tables = seed.defer_foreign_keys
    saved: list[tuple[str, str, str, str]] = []
    before = 0
    if tables:
        before = _foreign_key_count(conn, tables)
        found = conn.execute(raw(_FOREIGN_KEYS), {'t': list(tables)}).fetchall()
        saved = [(r[0], r[1], r[2], r[3]) for r in found]
        for schema, relation, name, _definition in saved:
            conn.execute(
                sql.SQL('ALTER TABLE {} DROP CONSTRAINT {}').format(
                    sql.Identifier(schema, relation), sql.Identifier(name)
                )
            )
    with Recorder() as recorder:
        if seed.on is None:
            handle = seed.recipe(conn)
        elif parent_handle is None:
            msg = (
                f'{seed.recipe_id}: a layered recipe takes the parent_handle of {seed.on.recipe_id}'
            )
            raise TypeError(msg)
        else:
            handle = seed.recipe(conn, parent_handle)
    for schema, relation, name, definition in saved:
        conn.execute(
            sql.SQL('ALTER TABLE {} ADD CONSTRAINT {} {}').format(
                sql.Identifier(schema, relation), sql.Identifier(name), raw(definition)
            )
        )
    if tables and (after := _foreign_key_count(conn, tables)) != before:
        msg = f'{seed.recipe_id}: {before} foreign keys before the recipe, {after} after it'
        raise SeedBuildError(msg)
    return policy.normalise_handle(handle), recorder.files()


@dataclass(frozen=True)
class CacheSetup:
    """What a ``SeedCache`` needs from the server that holds it."""

    conninfo: Callable[[str], str]
    """The superuser's conninfo for a database on the cache server."""
    build_base: Callable[[str], None]
    """Create and migrate the named base database."""
    template_parts: Callable[[], dict[str, str]]
    """The fingerprint parts of this run's own freshly migrated template."""
    image_id: str
    server_command: Sequence[str]
    run_id: str
    worker: str
    strategy: str = COPY_STRATEGY
    max_age: timedelta = policy.SEED_MAX_AGE
    cap_gb: float = DEFAULT_CACHE_GB
    make_room: bool = False
    """Apply the cap before every build too, not only at the first use: for a server that holds one run's seeds in
    the memory or on the disk of a small host."""


@dataclass(frozen=True)
class _Entry:
    db_name: str
    handle: dict[str, Any]
    built_at: datetime
    """When its rows were built; a layered entry copies it from its parent."""


class SeedCache(CacheJanitor):
    """The cache on one server: the registry, the bases, the seeds and the copies handed to modules."""

    def __init__(self, setup: CacheSetup) -> None:
        if setup.strategy not in STRATEGIES:
            msg = f'the copy strategy is one of {sorted(STRATEGIES)}, not {setup.strategy!r}'
            raise ValueError(msg)
        super().__init__(setup.conninfo, setup.run_id, setup.max_age, setup.cap_gb)
        self._s = setup
        self._started = False
        self._verified: set[str] = set()
        self._template: dict[str, str] | None = None
        self._version: str | None = None

    # --- connections ---------------------------------------------------------------------------------

    def _create(self, name: str, template: str) -> None:
        statement = sql.SQL('CREATE DATABASE {} TEMPLATE {} STRATEGY {}').format(
            sql.Identifier(name), sql.Identifier(template), raw(self._s.strategy)
        )

        def run() -> None:
            with self._admin() as conn:
                conn.execute(statement)

        policy.retry_in_use(run)

    # --- the first use in a process ------------------------------------------------------------------

    def _start(self) -> None:
        if self._started:
            return
        self.ensure_registry()
        self.register_run()
        with self._locks.hold('global', wait=False) as got:
            if got:
                self.boot_check()
                self.sweep()
                self.evict()
        self._started = True

    # --- the base ------------------------------------------------------------------------------------

    def _ensure_base(self) -> tuple[str, str]:
        """The migrated base of this run's schema: ``(database name, base key)``.

        The base is named by its key, which holds the fingerprint of the template this run migrated, and the
        cached base is read again against that fingerprint: a base that drifted is dropped with every seed on it."""
        if self._template is None:
            self._template = self._s.template_parts()
            with self._admin() as conn:
                self._version = str(scalar(conn, 'SELECT version()'))
        fingerprint = policy.combine_parts(self._template)
        key = policy.base_key(
            fingerprint=fingerprint,
            server_command=self._s.server_command,
            version=self._version or '',
            image_id=self._s.image_id,
        )
        name = policy.base_name(key)
        with self._locks.hold(f'base:{key[:16]}'):
            if name in self._verified and self._exists(name):
                return name, key
            self._verified.discard(name)
            if self._exists(name):
                if policy.combine_parts(self._parts_of(name)) == fingerprint:
                    self._verified.add(name)
                    return name, key
                self._forget_base(name, key)
            self._s.build_base(name)
            built = self._parts_of(name)
            if policy.combine_parts(built) != fingerprint:
                self._drop(name)
                msg = (
                    f'a base migrated in this run differs from the run template in '
                    f'{policy.differing_parts(self._template, built)}: something in them is random or '
                    'from the clock; leave it out of the fingerprint'
                )
                raise BaseNotReproducibleError(msg)
            self._verified.add(name)
        return name, key

    def _parts_of(self, database: str) -> dict[str, str]:
        with psycopg.connect(self._s.conninfo(database), autocommit=True) as conn:
            return fingerprint_parts(conn)

    def _forget_base(self, name: str, key: str) -> None:
        with self._registry() as conn:
            rows = conn.execute(
                'SELECT db_name FROM seed_cache_entries WHERE base_key = %s', (key,)
            ).fetchall()
            for (db_name,) in rows:
                self._drop(db_name)
            conn.execute('DELETE FROM seed_cache_entries WHERE base_key = %s', (key,))
        self._drop(name)

    # --- one module's seed ---------------------------------------------------------------------------

    def copy_into(self, seed: Seed, name: str) -> Copied:
        """Create the database ``name`` as a copy of the seed (built first when no valid entry exists; for a
        layered seed the parents first); return the seed's handle and where the seconds went."""
        self._start()
        timing = CopyTiming()
        try:
            return Copied(self._copy_into(seed, name, timing), timing)
        except psycopg.errors.InvalidCatalogName:
            # a sweep of another process dropped the base between its check and the copy
            self._verified.clear()
        return Copied(self._copy_into(seed, name, timing), timing)

    def _copy_into(self, seed: Seed, name: str, timing: CopyTiming) -> dict[str, Any]:
        base, key = self._ensure_base()

        def copy(entry: _Entry) -> None:
            started = time.perf_counter()
            self._create(name, entry.db_name)
            timing.copy_s += time.perf_counter() - started
            self._touch(entry.db_name)

        return self._with_entry(seed, base, key, timing, copy).handle

    def _with_entry(
        self,
        seed: Seed,
        base: str,
        key: str,
        timing: CopyTiming,
        use: Callable[[_Entry], None],
    ) -> _Entry:
        """Call ``use`` on the valid entry of ``seed``, built first when there is none, while the seed's key
        is held (shared on a hit, so copies run in parallel and an eviction cannot drop the entry mid-copy)."""
        for _ in range(_PARENT_TRIES):
            try:
                return self._with_entry_once(seed, base, key, timing, use)
            except _ParentGoneError:
                continue
        msg = f'{seed.recipe_id}: its parent was evicted {_PARENT_TRIES} times in a row while it was built'
        raise SeedBuildError(msg)

    def _with_entry_once(
        self,
        seed: Seed,
        base: str,
        key: str,
        timing: CopyTiming,
        use: Callable[[_Entry], None],
    ) -> _Entry:
        # The parent first, with its own key released before this seed's is taken: no lock is ever held
        # while waiting for a lock of a seed above it, so builds of a parent and of its children cannot
        # wait on each other. Taking the entry marks the parent as used, so it outlives its children in
        # the least-recently-used order.
        parent = (
            self._with_entry(seed.on, base, key, timing, lambda e: self._touch(e.db_name))
            if seed.on
            else None
        )
        parent_db = parent.db_name if parent else ''
        lock = seed_lock_name(seed.recipe_id, key)
        with self._locks.hold(lock, shared=True):
            if hit := self._lookup(seed, key, parent_db):
                use(hit)
                return hit
        with self._locks.hold(lock):
            entry = self._lookup(seed, key, parent_db) or self._build(
                seed, base, key, parent, timing
            )
            use(entry)
            return entry

    def _lookup(self, seed: Seed, key: str, parent_db: str) -> _Entry | None:
        with self._registry() as conn:
            rows = conn.execute(
                'SELECT db_name, files, handle, built_at FROM seed_cache_entries '
                'WHERE recipe_id = %s AND base_key = %s AND parent_db = %s AND built_at > now() - %s '
                'ORDER BY built_at DESC',
                (seed.recipe_id, key, parent_db, self._s.max_age),
            ).fetchall()
        for db_name, files, handle, built_at in rows:
            records = [FileRecord.from_json(f) for f in files]
            if files_unchanged(records) and self._exists(db_name):
                return _Entry(db_name, handle, built_at)
        return None

    def _touch(self, db_name: str) -> None:
        with self._registry() as conn:
            conn.execute(
                'UPDATE seed_cache_entries SET last_used_at = now() WHERE db_name = %s', (db_name,)
            )
            conn.execute(
                'UPDATE seed_runs SET heartbeat_at = now() WHERE run_id = %s', (self._s.run_id,)
            )

    def _build(
        self, seed: Seed, base: str, key: str, parent: _Entry | None, timing: CopyTiming
    ) -> _Entry:
        started = time.perf_counter()
        timing.hit = False
        prefix = policy.build_prefix(seed.recipe_id, key)
        with (
            self._admin() as admin
        ):  # stale builds of this recipe: this process holds its exclusive key
            stale = [
                r[0]
                for r in admin.execute(
                    'SELECT datname FROM pg_database WHERE starts_with(datname, %s)', (prefix,)
                ).fetchall()
            ]
        for name in stale:
            self._drop(name)
        build = f'{prefix}{int(time.time())}'
        parent_db = parent.db_name if parent else ''
        try:
            if parent is None:
                self._make_room()
                with self._locks.hold(f'base:{key[:16]}', shared=True):
                    self._create(build, base)
            else:
                assert seed.on is not None  # a parent entry exists only for a layered seed
                with self._locks.hold(seed_lock_name(seed.on.recipe_id, key), shared=True):
                    self._make_room()  # never the parent: its key is held
                    if not self._registered(parent.db_name):
                        raise _ParentGoneError
                    self._create(build, parent.db_name)
            with recipe_connection(self._s.conninfo(build)) as conn:
                handle, records = run_recipe(conn, seed, parent.handle if parent else None)
            self._end_sessions(build)
            final = policy.seed_name(seed.recipe_id, key, files_hash(records), parent_db)
            with self._locks.hold('global', shared=True):
                policy.retry_in_use(lambda: self._rename(build, final))
                built_at = self._insert(final, seed, key, records, handle, parent)
        except BaseException:
            self._drop(build)
            raise
        timing.build_s += time.perf_counter() - started
        return _Entry(final, handle, built_at)

    def _make_room(self) -> None:
        if self._s.make_room:
            self.evict()

    def _registered(self, db_name: str) -> bool:
        with self._registry() as conn:
            return (
                conn.execute(
                    'SELECT 1 FROM seed_cache_entries WHERE db_name = %s', (db_name,)
                ).fetchone()
                is not None
            ) and self._exists(db_name)

    def _end_sessions(self, database: str) -> None:
        """End every other session on a build database before it is renamed and copied.

        ``ALTER DATABASE ... RENAME`` and ``CREATE DATABASE ... TEMPLATE`` refuse a database another session
        is on (SQLSTATE 55006; https://www.postgresql.org/docs/18/sql-createdatabase.html, "no other sessions
        can be connected to the template database"). A session left on the build can only be the recipe's
        own, a pooled connection its process has not closed yet (the round of 13 Dec failed 10 setups so): no
        one else knows the name, and this process holds the recipe's key exclusive. ``pg_terminate_backend``
        with a timeout waits for each to exit (https://www.postgresql.org/docs/18/functions-admin.html)."""
        with self._admin() as conn:
            conn.execute(
                'SELECT pg_terminate_backend(pid, %s) FROM pg_stat_activity '
                'WHERE datname = %s AND pid <> pg_backend_pid()',
                (_END_SESSION_WAIT_MS, database),
            )

    def _rename(self, build: str, final: str) -> None:
        with self._admin() as conn:
            conn.execute(
                sql.SQL('ALTER DATABASE {} RENAME TO {}').format(
                    sql.Identifier(build), sql.Identifier(final)
                )
            )
            conn.execute(
                sql.SQL('ALTER DATABASE {} WITH ALLOW_CONNECTIONS false IS_TEMPLATE true').format(
                    sql.Identifier(final)
                )
            )

    def _insert(
        self,
        name: str,
        seed: Seed,
        key: str,
        records: list[FileRecord],
        handle: dict[str, Any],
        parent: _Entry | None,
    ) -> datetime:
        with self._admin() as admin:
            size = int(scalar(admin, 'SELECT pg_database_size(%s)', (name,)))
        with self._registry() as conn:
            # A layered entry is as old as the parent it was copied from: its rows are as old as theirs,
            # and the age limit is about the rows (``SEED_MAX_AGE``).
            row = conn.execute(
                'INSERT INTO seed_cache_entries (db_name, recipe_id, base_key, files_hash, files, handle, '
                'size_bytes, parent_db, built_at) VALUES (%s, %s, %s, %s, %s, %s, %s, %s, '
                'coalesce(%s, now())) '
                'ON CONFLICT (db_name) DO UPDATE SET '
                'files = excluded.files, handle = excluded.handle, size_bytes = excluded.size_bytes, '
                'built_at = excluded.built_at, last_used_at = now() RETURNING built_at',
                (
                    name,
                    seed.recipe_id,
                    key,
                    files_hash(records),
                    Jsonb([r.to_json() for r in records]),
                    Jsonb(handle),
                    size,
                    parent.db_name if parent else '',
                    parent.built_at if parent else None,
                ),
            ).fetchone()
        assert row is not None
        return row[0]


# --- the server a run caches on ---------------------------------------------------------------------


@dataclass(frozen=True)
class CacheChoice:
    """Where a run's seeded modules build, cache and copy."""

    url: str | None
    """The seed server's URL, or ``None``: the worker's own server, for this run only."""
    reason: str
    image_id: str = ''
    """The content id of the image the seed server runs, when it is used."""

    def header(self) -> str:
        if self.url is None:
            return f'db seed cache: per run ({self.reason})'
        return f'db seed cache: persistent {self.reason}'


def image_content_id(inspected: Mapping[str, Any]) -> str:
    """What an image runs, from its ``docker image inspect`` record: the file system layers and the settings a
    container starts with. The labels are left out: a round stamps its commit into
    ``org.opencontainers.image.revision``, so the image id changes with every commit while the server is the
    same, and a cache keyed by the id never served a second round."""
    layers = (inspected.get('RootFS') or {}).get('Layers')
    if not layers:
        msg = 'the image record names no layers'
        raise ValueError(msg)
    config = {k: v for k, v in (inspected.get('Config') or {}).items() if k != 'Labels'}
    platform = [inspected.get('Os'), inspected.get('Architecture')]
    payload = json.dumps([layers, config, platform], sort_keys=True)
    return f'content:{hashlib.sha256(payload.encode()).hexdigest()}'


def docker_image_ids(container: str, image: str) -> tuple[str, str]:
    """What the running seed container and the current ``image`` tag run (:func:`image_content_id`). One that
    cannot be read answers a text of its own, so two failures never look like one image."""

    def inspect(argv: list[str]) -> str:
        done = subprocess.run(
            argv, capture_output=True, text=True, timeout=_DOCKER_TIMEOUT_S, check=False
        )  # fixed argv
        if done.returncode != 0 or not done.stdout.strip():
            raise ValueError(done.stderr.strip() or 'no output')
        return done.stdout.strip()

    def content(what: str, ref: Callable[[], str]) -> str:
        try:
            [record] = json.loads(inspect(['docker', 'image', 'inspect', ref()]))
            return image_content_id(record)
        except ValueError as exc:
            return f'unavailable: {what}: {exc}'

    return (
        content(
            f'container {container}',
            lambda: inspect(['docker', 'inspect', '--format', '{{.Image}}', container]),
        ),
        content(f'image {image}', lambda: image),
    )


def server_reachable(url: str) -> bool:
    try:
        psycopg.connect(url, connect_timeout=_PROBE_TIMEOUT_S).close()
    except psycopg.OperationalError:
        return False
    return True


def choose_cache_server(
    url: str | None,
    *,
    reachable: Callable[[str], bool] = server_reachable,
    image_ids: Callable[[], tuple[str, str]],
) -> CacheChoice:
    """The seed server when it is set, up and runs the current image; else the worker's own server."""
    if not url:
        return CacheChoice(None, f'{SERVER_URL_ENV} unset')
    info = psycopg.conninfo.conninfo_to_dict(url)
    where = f'{info.get("host", "?")}:{info.get("port", "5432")}'
    if not reachable(url):
        return CacheChoice(None, f'the seed server at {where} is unreachable')
    running, current = image_ids()
    if running != current:
        return CacheChoice(
            None,
            f'the seed server at {where} runs image {running}, the current tag is {current}: '
            'restart it with `make test-seed-server`',
        )
    return CacheChoice(url, f'{where}, image {running}', running)


# --- what a module and a run see ------------------------------------------------------------------


class _SeededDatabase(Protocol):
    seed: Mapping[str, Any]

    def conninfo(self, role: str = ...) -> str: ...


def seed_handle(database: _SeededDatabase, seed: Seed) -> Mapping[str, Any]:
    """The handle of a module's seed: the cache's, or, where the cache is off (the chapter 2 gate runs
    on its own database), the recipe run on that database as it always was.

    With the cache on, a database without a handle belongs to a module that took the fixture of a seeded module
    and not its seed: it would build the whole world again in its own database, unseen, so it is refused."""
    if database.seed:
        return database.seed
    if not cache_off():
        msg = f'{seed.recipe_id}: the module that reads this seed must declare it (PG_SEED or PG_MODULE_OWN_SEED)'
        raise TypeError(msg)
    handle: Mapping[str, Any] | None = None
    with recipe_connection(database.conninfo('super')) as conn:
        for layer in seed.chain():  # a layered seed runs on the one database, parents first
            handle = policy.normalise_handle(
                layer.recipe(conn) if handle is None else layer.recipe(conn, handle)
            )
    return handle or {}


def append_size_line(
    path: str, module: str, database: str, size: int, timing: CopyTiming | None = None
) -> None:
    """One JSON line per module database, for the wave sweep's size report (plan 5.1, "Size log").

    A seeded module's line also says whether its seed was found (``hit``) or built (``miss``), the seconds
    this module's setup spent building seeds (``build_s``, the parents' included) and copying the entry
    (``copy_s``): the numbers that tell a cold run from a warm one and a build from a copy.
    One ``write`` of one short line to a file opened for append, so concurrent workers do not interleave."""
    line: dict[str, Any] = {'module': module, 'database': database, 'bytes': size}
    if timing is not None:
        line |= {
            'result': 'hit' if timing.hit else 'miss',
            'build_s': round(timing.build_s, 2),
            'copy_s': round(timing.copy_s, 2),
        }
    with Path(path).open('a', encoding='utf-8') as log:
        log.write(json.dumps(line) + '\n')
