"""The upkeep of the seed cache's server: its registry, the locks, the boot check, the orphan sweep, the
eviction and the prune (plan ``docs/design/db_test_speed_plan.md`` 5.3 and 5.4, plan 27 lane D1).

``CacheJanitor`` holds what needs only a server's superuser connection and the pure rules of ``seed_policy``;
``seed_cache.SeedCache`` builds on it and adds the base, the builds and the copies, and ``seed_server``
(``make test-seed-prune``) runs ``prune`` with no seed to build.
"""

from __future__ import annotations

import os
import socket
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

import psycopg
from fixtures import seed_policy as policy
from psycopg import sql


if TYPE_CHECKING:
    from collections.abc import Callable, Iterator
    from datetime import datetime, timedelta

CACHE_GB_ENV = 'OP_TEST_SEED_CACHE_GB'

REGISTRY_DDL = (
    (
        'CREATE TABLE IF NOT EXISTS seed_cache_entries (db_name text PRIMARY KEY, recipe_id text NOT NULL, '
        'base_key text NOT NULL, files_hash text NOT NULL, files jsonb NOT NULL, handle jsonb NOT NULL, '
        'size_bytes bigint NOT NULL, built_at timestamptz NOT NULL DEFAULT now(), '
        'last_used_at timestamptz NOT NULL DEFAULT now())'
    ),
    ("ALTER TABLE seed_cache_entries ADD COLUMN IF NOT EXISTS parent_db text NOT NULL DEFAULT ''"),
    (
        'CREATE TABLE IF NOT EXISTS seed_runs (run_id text PRIMARY KEY, host text NOT NULL, pid int NOT NULL, '
        'started_at timestamptz NOT NULL DEFAULT now(), heartbeat_at timestamptz NOT NULL DEFAULT now())'
    ),
    (
        'CREATE TABLE IF NOT EXISTS seed_server_boots (postmaster_start timestamptz PRIMARY KEY, '
        'recovered boolean NOT NULL)'
    ),
)


class SeedBuildBusyError(RuntimeError):
    """A lock another process holds was not released within the deadline."""


def raw(text: str) -> sql.SQL:
    """A statement the server produced or a constant of this module: ``psycopg`` types ``sql.SQL`` as literal."""
    return sql.SQL(text)


class Locks:
    """Session advisory locks on the maintenance database, each on a connection of its own.

    Advisory locks are per database, so every lock goes through ``postgres``. A lock is released when its
    connection closes (https://www.postgresql.org/docs/18/explicit-locking.html#ADVISORY-LOCKS). A wait
    ends at the deadline with the holder named."""

    def __init__(
        self,
        conninfo: Callable[[str], str],
        run_id: str,
        deadline_s: float = policy.LOCK_DEADLINE_S,
    ) -> None:
        self._conninfo = conninfo
        self._run_id = run_id
        self._deadline_s = deadline_s

    @contextmanager
    def hold(self, name: str, *, shared: bool = False, wait: bool = True) -> Iterator[bool]:
        """Hold the lock ``name`` for the block. With ``wait=False`` the block gets whether it was taken."""
        key = policy.advisory_key(name)
        label = f'op-seed:{self._run_id}:{name}'[:63]
        conninfo = psycopg.conninfo.make_conninfo(
            self._conninfo('postgres'), application_name=label
        )
        query = (
            'SELECT pg_try_advisory_lock_shared(%s)'
            if shared
            else 'SELECT pg_try_advisory_lock(%s)'
        )
        with psycopg.connect(conninfo, autocommit=True) as conn:

            def attempt() -> bool:
                row = conn.execute(query, (key,)).fetchone()
                return bool(row and row[0])

            if wait:
                if not policy.acquire(attempt, deadline_s=self._deadline_s):
                    raise SeedBuildBusyError(self._busy_message(conn, name, key))
                got = True
            else:
                got = attempt()
            yield got

    def _busy_message(self, conn: psycopg.Connection[Any], name: str, key: int) -> str:
        classid, objid = policy.lock_parts(key)
        holders = [
            r[0]
            for r in conn.execute(
                'SELECT a.application_name FROM pg_locks l JOIN pg_stat_activity a ON a.pid = l.pid '
                "WHERE l.locktype = 'advisory' AND l.classid::bigint = %s AND l.objid::bigint = %s "
                'AND l.objsubid = 1 AND l.granted',
                (classid, objid),
            ).fetchall()
        ]
        return (
            f'the lock {name!r} was not free within {self._deadline_s:.0f} s; held by '
            f'{holders or "an unknown session"}'
        )


def scalar(conn: psycopg.Connection[Any], query: str, params: tuple[Any, ...] | None = None) -> Any:
    row = conn.execute(raw(query), params).fetchone()
    return row[0] if row else None


def pid_alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    # an ended process keeps its number until its parent takes its exit code: state Z, the first field after the name
    # (https://man7.org/linux/man-pages/man5/proc_pid_stat.5.html); no such file where the host has no /proc
    try:
        stat = Path(f'/proc/{pid}/stat').read_text()
    except OSError:
        return True
    return stat.rpartition(')')[2].split()[0] != 'Z'


def seed_lock_name(recipe_id: str, key: str) -> str:
    """The advisory lock of one recipe on one base: builders and evictors hold it exclusive, a copy shared."""
    return f'seed:{recipe_id}:{key[:16]}'


class CacheJanitor:
    """The registry and the upkeep of one cache server: the sweep, the eviction and the prune."""

    def __init__(
        self,
        conninfo: Callable[[str], str],
        run_id: str,
        max_age: timedelta = policy.SEED_MAX_AGE,
        cap_gb: float = 0.0,
    ) -> None:
        self._conninfo = conninfo
        self._run_id = run_id
        self._max_age = max_age
        self._cap_gb = cap_gb
        self._locks = Locks(conninfo, run_id)

    # --- connections ---------------------------------------------------------------------------------

    def _admin(self) -> psycopg.Connection[Any]:
        return psycopg.connect(self._conninfo('postgres'), autocommit=True)

    def _registry(self) -> psycopg.Connection[Any]:
        return psycopg.connect(self._conninfo(policy.REGISTRY_DB), autocommit=True)

    def _exists(self, name: str) -> bool:
        with self._admin() as conn:
            return (
                conn.execute('SELECT 1 FROM pg_database WHERE datname = %s', (name,)).fetchone()
                is not None
            )

    def _drop(self, name: str) -> None:
        with self._admin() as conn:
            if conn.execute('SELECT 1 FROM pg_database WHERE datname = %s', (name,)).fetchone():
                conn.execute(
                    sql.SQL('ALTER DATABASE {} WITH IS_TEMPLATE false').format(sql.Identifier(name))
                )
            conn.execute(
                sql.SQL('DROP DATABASE IF EXISTS {} WITH (FORCE)').format(sql.Identifier(name))
            )

    def ensure_registry(self) -> None:
        """Create the registry database and its tables when they are not there (one process at a time:
        ``ALTER TABLE`` takes an exclusive lock)."""
        with self._locks.hold('registry-init'):
            with self._admin() as conn:
                if not conn.execute(
                    'SELECT 1 FROM pg_database WHERE datname = %s', (policy.REGISTRY_DB,)
                ).fetchone():
                    conn.execute(
                        sql.SQL('CREATE DATABASE {}').format(sql.Identifier(policy.REGISTRY_DB))
                    )
            with self._registry() as conn:
                for statement in REGISTRY_DDL:
                    conn.execute(raw(statement))

    def register_run(self) -> None:
        with self._registry() as conn:
            conn.execute(
                'INSERT INTO seed_runs (run_id, host, pid) VALUES (%s, %s, %s) ON CONFLICT (run_id) '
                'DO UPDATE SET host = excluded.host, pid = excluded.pid, heartbeat_at = now()',
                (self._run_id, socket.gethostname(), os.getpid()),
            )

    def boot_check(self) -> None:
        """Drop every entry when the server recovered from a crash (plan 5.4, "Boot check")."""
        with self._registry() as conn:
            start = scalar(conn, 'SELECT pg_postmaster_start_time()')
            if conn.execute(
                'SELECT 1 FROM seed_server_boots WHERE postmaster_start = %s', (start,)
            ).fetchone():
                return
            reset = scalar(conn, 'SELECT stats_reset FROM pg_stat_checkpointer')
            has_entries = bool(scalar(conn, 'SELECT EXISTS (SELECT 1 FROM seed_cache_entries)'))
            recovered = policy.crash_recovered(
                postmaster_start=start, stats_reset=reset, has_entries=has_entries
            )
            if recovered:
                for (name,) in conn.execute('SELECT db_name FROM seed_cache_entries').fetchall():
                    self._drop(name)
                conn.execute('DELETE FROM seed_cache_entries')
            conn.execute(
                'INSERT INTO seed_server_boots (postmaster_start, recovered) VALUES (%s, %s) '
                'ON CONFLICT DO NOTHING',
                (start, recovered),
            )

    def sweep(self) -> None:
        """Drop what a dead or unknown run left, and the rows and databases that no longer match."""
        with self._admin() as admin:
            databases = [
                r[0]
                for r in admin.execute(
                    r"SELECT datname FROM pg_database WHERE datname LIKE 'op\_seed\_%'"
                ).fetchall()
            ]
        with self._registry() as conn:
            now = scalar(conn, 'SELECT now()')
            entries = conn.execute('SELECT db_name, base_key FROM seed_cache_entries').fetchall()
            runs = {
                r[0]: policy.RunRow(*r)
                for r in conn.execute(
                    'SELECT run_id, host, pid, heartbeat_at FROM seed_runs'
                ).fetchall()
            }
        plan = policy.select_orphans(
            databases=databases,
            entries=[e[0] for e in entries],
            base_keys=[e[1] for e in entries],
            runs=runs,
            now=now,
            host=socket.gethostname(),
            pid_alive=pid_alive,
        )
        for name in (*plan.copies, *plan.builds, *plan.seeds):
            self._drop(name)
        for name in plan.bases:
            with self._locks.hold(f'base:{name.rsplit("_", 1)[1]}', wait=False) as got:
                if got:
                    self._drop(name)
        with self._registry() as conn:
            for name in plan.rows_without_database:
                conn.execute('DELETE FROM seed_cache_entries WHERE db_name = %s', (name,))
            for run_id in plan.dead_runs:
                conn.execute('DELETE FROM seed_runs WHERE run_id = %s', (run_id,))

    def _entries(self) -> tuple[datetime, list[policy.EntryRow]]:
        with self._registry() as conn:
            now = scalar(conn, 'SELECT now()')
            rows = [
                policy.EntryRow(*r)
                for r in conn.execute(
                    'SELECT db_name, recipe_id, base_key, built_at, last_used_at, size_bytes, parent_db '
                    'FROM seed_cache_entries'
                ).fetchall()
            ]
        return now, rows

    def _cap_bytes(self) -> float:
        given = os.environ.get(CACHE_GB_ENV, '').strip()
        return (float(given) if given else self._cap_gb) * 2**30

    def _drop_entries(self, names: list[str], rows: list[policy.EntryRow]) -> list[policy.EntryRow]:
        """Drop the named entries that no build or copy holds, each under its recipe's key; return them."""
        by_name = {r.db_name: r for r in rows}
        dropped: list[policy.EntryRow] = []
        for name in names:
            row = by_name[name]
            with self._locks.hold(seed_lock_name(row.recipe_id, row.base_key), wait=False) as got:
                if not got:
                    continue  # a build or a copy of it is running
                self._drop(name)
                with self._registry() as conn:
                    conn.execute('DELETE FROM seed_cache_entries WHERE db_name = %s', (name,))
                dropped.append(row)
        return dropped

    def evict(self) -> None:
        now, rows = self._entries()
        names = policy.select_evictions(
            rows, now=now, max_age=self._max_age, cap_bytes=self._cap_bytes()
        )
        self._drop_entries(names, rows)

    def prune(self, *, on_start: bool = False) -> PruneReport:
        """The clean-up between rounds (``make test-seed-prune``): the orphan sweep, the entries
        ``policy.select_prune`` names, then a checkpoint so the
        server recycles the WAL the drops left behind
        (https://www.postgresql.org/docs/18/sql-checkpoint.html). ``on_start`` (the server start) applies
        only the age rule while a run is live (``policy.prune_cap_bytes``)."""
        with self._locks.hold('global'):
            self.sweep()
            now, rows = self._entries()
            with self._registry() as conn:
                runs = [
                    policy.RunRow(*r)
                    for r in conn.execute(
                        'SELECT run_id, host, pid, heartbeat_at FROM seed_runs'
                    ).fetchall()
                ]
            cap = policy.prune_cap_bytes(
                self._cap_bytes(),
                runs,
                on_start=on_start,
                now=now,
                host=socket.gethostname(),
                pid_alive=pid_alive,
            )
            names = policy.select_prune(rows, now=now, max_age=self._max_age, cap_bytes=cap)
            dropped = self._drop_entries(names, rows)
        with self._admin() as conn:
            conn.execute('CHECKPOINT')
        return PruneReport(
            entries=[r.db_name for r in dropped],
            freed_bytes=sum(r.size_bytes for r in dropped),
            kept_bytes=sum(r.size_bytes for r in rows) - sum(r.size_bytes for r in dropped),
        )


@dataclass(frozen=True)
class PruneReport:
    entries: list[str]
    """The seed databases dropped."""
    freed_bytes: int
    kept_bytes: int

    def summary(self) -> str:
        gib = 2**30
        return (
            f'pruned {len(self.entries)} seed databases ({self.freed_bytes / gib:.1f} GiB), '
            f'{self.kept_bytes / gib:.1f} GiB kept'
        )
