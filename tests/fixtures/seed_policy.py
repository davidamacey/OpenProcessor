"""The rules of the seed cache that need no database: names, keys, the catalog fingerprint's SQL, what to
evict and what to sweep, and the retry and lock arithmetic (plan 5.3).

Everything here is a pure function over values, so each rule is tested offline; ``seed_cache`` applies
them to a server.
"""

from __future__ import annotations

import hashlib
import json
import re
import time
from dataclasses import dataclass
from datetime import datetime, timedelta
from typing import TYPE_CHECKING, Any

import psycopg.errors


if TYPE_CHECKING:
    from collections.abc import Callable, Iterable, Mapping, Sequence

SEED_MAX_AGE = timedelta(hours=6)
"""A seed writes ``now()``-relative times (``tests/db/_plan_seed.py``), so an entry older than this is not used."""
RUN_STALE = timedelta(hours=2)
BUILD_STALE = timedelta(minutes=30)
SEED_SETUP_TIMEOUT_S = 1500.0
"""pytest-timeout's limit, in place of the test's own, while a module's seed is looked up, built and copied
(``fixtures.postgres``): a cold build of a product-size seed is a one-off setup, and under twelve workers on
the seed server it ran past the 400 s test timeout (the round of 13 Dec). Below ``BUILD_STALE``, so the sweep
never takes a build that is still within its limit for an abandoned one."""
LOCK_DEADLINE_S = 1200.0
"""Below ``SEED_SETUP_TIMEOUT_S``, so a wait on a peer's build ends with a named error and not a timeout."""
LOCK_POLL_S = 0.2
IN_USE_TRIES = 10
IN_USE_PAUSE_S = 0.5
IN_USE_SQLSTATE = '55006'

REGISTRY_DB = 'op_seed_registry'
VOLATILE_TYPES = frozenset({'uuid', 'timestamp', 'timestamptz'})
"""The upgrade fills these at random or from the clock, so two migrations of one revision differ in them."""

_NAME_BASE = re.compile(r'^op_seed_base_(?P<key>[0-9a-f]{16})$')
_NAME_SEED = re.compile(r'^op_seed_(?P<key>[0-9a-f]{20})$')
_NAME_BUILD = re.compile(r'^op_seed_(?P<key>[0-9a-f]{20})_build_(?P<epoch>\d+)$')
_NAME_COPY = re.compile(r'^op_seed_copy_(?P<run>[0-9a-f]{8})_(?P<worker>[a-z0-9]+)_(?P<n>\d+)$')

_USER_SCHEMAS = "n.nspname NOT IN ('pg_catalog', 'information_schema') AND n.nspname !~ '^pg_toast'"
_NOT_OF_AN_EXTENSION = (
    "NOT EXISTS (SELECT 1 FROM pg_depend d WHERE d.classid = 'pg_class'::regclass "
    "AND d.objid = c.oid AND d.deptype = 'e')"
)
STRUCTURE_QUERIES: tuple[tuple[str, str], ...] = (
    (
        'functions',
        (
            'SELECT p.oid::regprocedure::text, pg_get_functiondef(p.oid) FROM pg_proc p '
            f'JOIN pg_namespace n ON n.oid = p.pronamespace WHERE {_USER_SCHEMAS} '
            "AND p.prokind IN ('f', 'p') AND NOT EXISTS (SELECT 1 FROM pg_depend d "
            "WHERE d.classid = 'pg_proc'::regclass AND d.objid = p.oid AND d.deptype = 'e') ORDER BY 1"
        ),
    ),
    (
        'indexes',
        (
            'SELECT i.indexrelid::regclass::text, pg_get_indexdef(i.indexrelid) FROM pg_index i '
            'JOIN pg_class c ON c.oid = i.indrelid JOIN pg_namespace n ON n.oid = c.relnamespace '
            f'WHERE {_USER_SCHEMAS} AND {_NOT_OF_AN_EXTENSION} ORDER BY 1'
        ),
    ),
    (
        'constraints',
        (
            'SELECT c.conrelid::regclass::text, c.conname, pg_get_constraintdef(c.oid) '
            'FROM pg_constraint c JOIN pg_namespace n ON n.oid = c.connamespace '
            f'WHERE {_USER_SCHEMAS} ORDER BY 1, 2'
        ),
    ),
    (
        'triggers',
        (
            'SELECT t.tgrelid::regclass::text, t.tgname, pg_get_triggerdef(t.oid) FROM pg_trigger t '
            'WHERE NOT t.tgisinternal ORDER BY 1, 2'
        ),
    ),
    (
        'views',
        (
            'SELECT c.oid::regclass::text, pg_get_viewdef(c.oid) FROM pg_class c '
            f"JOIN pg_namespace n ON n.oid = c.relnamespace WHERE c.relkind IN ('v', 'm') AND {_USER_SCHEMAS} "
            'ORDER BY 1'
        ),
    ),
    (
        'policies',
        (
            'SELECT schemaname, tablename, policyname, permissive, roles::text, cmd, qual, with_check '
            'FROM pg_policies ORDER BY 1, 2, 3'
        ),
    ),
    (
        'columns',
        (
            'SELECT a.attrelid::regclass::text, a.attname, format_type(a.atttypid, a.atttypmod), '
            'a.attnotnull, a.attidentity, a.attgenerated, pg_get_expr(d.adbin, d.adrelid) '
            'FROM pg_attribute a JOIN pg_class c ON c.oid = a.attrelid '
            'JOIN pg_namespace n ON n.oid = c.relnamespace '
            'LEFT JOIN pg_attrdef d ON d.adrelid = a.attrelid AND d.adnum = a.attnum '
            "WHERE a.attnum > 0 AND NOT a.attisdropped AND c.relkind IN ('r', 'p', 'v', 'm', 'f') "
            f'AND {_USER_SCHEMAS} AND {_NOT_OF_AN_EXTENSION} '
            'ORDER BY a.attrelid::regclass::text, a.attnum'
        ),
    ),
    ('extensions', 'SELECT extname, extversion FROM pg_extension ORDER BY 1'),
    (
        'grants',
        (
            'SELECT c.oid::regclass::text, c.relkind, c.relacl::text FROM pg_class c '
            'JOIN pg_namespace n ON n.oid = c.relnamespace '
            f"WHERE c.relkind IN ('r', 'p', 'v', 'm', 'S') AND {_USER_SCHEMAS} ORDER BY 1"
        ),
    ),
)
TABLE_COLUMNS_QUERY = (
    'SELECT c.oid::regclass::text, a.attname, t.typname FROM pg_class c '
    'JOIN pg_namespace n ON n.oid = c.relnamespace '
    'JOIN pg_attribute a ON a.attrelid = c.oid AND a.attnum > 0 AND NOT a.attisdropped '
    'JOIN pg_type t ON t.oid = a.atttypid '
    f"WHERE c.relkind IN ('r', 'p') AND NOT c.relispartition AND {_USER_SCHEMAS} "
    f'AND {_NOT_OF_AN_EXTENSION} ORDER BY 1, a.attnum'
)


def _quote(identifier: str) -> str:
    return '"' + identifier.replace('"', '""') + '"'


def row_hash_sql(table: str, columns: Sequence[tuple[str, str]]) -> str:
    """The statement that hashes a table's rows, as text and ordered, without its volatile columns.

    ``table`` is a regclass's text (already quoted); ``columns`` are ``(name, type name)``. A column of type
    ``uuid``, ``timestamp`` or ``timestamptz`` (or an array of one) is left out; a table with nothing else
    is counted."""
    kept = [name for name, typ in columns if typ.lstrip('_') not in VOLATILE_TYPES]
    if not kept:
        return f'SELECT count(*)::text FROM {table}'
    cols = ', '.join(_quote(name) for name in kept)
    return (
        "SELECT coalesce(md5(string_agg(r, E'\\n' ORDER BY r)), '') "
        f'FROM (SELECT ROW({cols})::text AS r FROM {table}) s'
    )


def combine_parts(parts: Mapping[str, str]) -> str:
    """The catalog fingerprint: one digest over the named parts."""
    return hashlib.sha256(json.dumps(sorted(parts.items())).encode()).hexdigest()


def differing_parts(left: Mapping[str, str], right: Mapping[str, str]) -> list[str]:
    """The names of the parts that differ, for the error that says why a base is not reproducible."""
    return sorted(name for name in left.keys() | right.keys() if left.get(name) != right.get(name))


def base_key(
    *, fingerprint: str, server_command: Sequence[str], version: str, image_id: str
) -> str:
    """The key of a migrated base: its catalog fingerprint, the server settings shared with the
    per-worker servers, the server's version and the image it runs."""
    payload = json.dumps([fingerprint, list(server_command), version, image_id])
    return hashlib.sha256(payload.encode()).hexdigest()


def base_name(key: str) -> str:
    return f'op_seed_base_{key[:16]}'


def seed_name(recipe_id: str, key: str, files_hash: str, parent: str = '') -> str:
    """The database name of a seed. A layered seed (``parent`` is its parent's database name) is named by the
    parent too, so a parent built again, under another name, leaves its children under names no lookup asks
    for; a seed without a parent keeps the name it always had."""
    parts = [recipe_id, key, files_hash, *([parent] if parent else [])]
    return 'op_seed_' + hashlib.sha256(json.dumps(parts).encode()).hexdigest()[:20]


def build_prefix(recipe_id: str, key: str) -> str:
    """The prefix of every build database of one recipe on one base (the files hash is not yet known)."""
    return (
        'op_seed_'
        + hashlib.sha256(json.dumps([recipe_id, key]).encode()).hexdigest()[:20]
        + '_build_'
    )


def copy_name(run_id: str, worker: str, number: int) -> str:
    return f'op_seed_copy_{run_id}_{worker}_{number}'


def normalise_handle(handle: object) -> dict[str, Any]:
    """The handle as JSON gives it back: what a later run will read must be what the builder returned."""
    if not isinstance(handle, dict) or not handle:
        msg = f'a seed recipe returns a non-empty dict (its handle), got {handle!r}'
        raise SeedHandleError(msg)
    try:
        text = json.dumps(handle, allow_nan=False)
    except (TypeError, ValueError) as exc:
        msg = f'a seed recipe returns what JSON can hold (str, int, float, bool, list, dict): {exc}'
        raise SeedHandleError(msg) from exc
    result: dict[str, Any] = json.loads(text)
    return result


class SeedHandleError(ValueError):
    """A recipe returned something that cannot be stored beside its seed."""


@dataclass(frozen=True)
class EntryRow:
    db_name: str
    recipe_id: str
    base_key: str
    built_at: datetime
    last_used_at: datetime
    size_bytes: int
    parent_db: str = ''
    """The database this entry was built from when its seed is layered (``Seed.on``); empty for a seed built
    from the migrated base."""


@dataclass(frozen=True)
class RunRow:
    run_id: str
    host: str
    pid: int
    heartbeat_at: datetime


def with_dependents(drop: Iterable[str], rows: Sequence[EntryRow]) -> list[str]:
    """``drop`` and every entry built from one of them, at any depth, and every entry whose parent is not in
    ``rows`` at all (a layered entry cannot outlive the database it was copied from)."""
    names = {r.db_name for r in rows}
    result = list(drop)
    gone = set(result)
    grew = True
    while grew:
        grew = False
        for row in rows:
            if (
                row.db_name not in gone
                and row.parent_db
                and (row.parent_db in gone or row.parent_db not in names)
            ):
                result.append(row.db_name)
                gone.add(row.db_name)
                grew = True
    return result


def _drop_until_under_cap(
    order: Iterable[EntryRow], alive: list[EntryRow], drop: list[str], cap_bytes: float
) -> list[EntryRow]:
    """Drop entries in ``order``, each with its dependents, until the total of ``alive`` fits ``cap_bytes``;
    return what is left."""
    for row in order:
        if sum(r.size_bytes for r in alive) <= cap_bytes:
            break
        if all(r.db_name != row.db_name for r in alive):
            continue  # already gone with its parent
        gone = with_dependents([row.db_name], alive)
        drop.extend(gone)
        alive = [r for r in alive if r.db_name not in gone]
    return alive


def _past_the_age(
    entries: list[EntryRow], now: datetime, max_age: timedelta
) -> tuple[list[str], list[EntryRow]]:
    """The names past ``max_age`` (oldest first) with their dependents, and the entries left."""
    old = [
        r.db_name for r in sorted(entries, key=lambda r: r.built_at) if now - r.built_at > max_age
    ]
    dropped = with_dependents(old, entries)
    return dropped, [r for r in entries if r.db_name not in set(dropped)]


def select_evictions(
    rows: Iterable[EntryRow], *, now: datetime, max_age: timedelta, cap_bytes: float
) -> list[str]:
    """Which entries to drop: those older than ``max_age`` first, then the least recently used while
    the total of the rest is over ``cap_bytes``; a layered entry goes with its parent."""
    drop, alive = _past_the_age(list(rows), now, max_age)
    _drop_until_under_cap(sorted(alive, key=lambda r: r.last_used_at), alive, drop, cap_bytes)
    return drop


def select_prune(
    rows: Iterable[EntryRow], *, now: datetime, max_age: timedelta, cap_bytes: float
) -> list[str]:
    """What ``make test-seed-prune`` drops: the entries past ``max_age``; then, only while the rest is over
    ``cap_bytes``, the entries of every base but the one used most recently (a schema no run is on now),
    and last the least recently used; a layered entry goes with its parent.

    A run's own eviction (``select_evictions``) never takes the older base first: a second checkout on the
    older schema may be running at that moment. The prune is the explicit clean-up between rounds."""
    drop, alive = _past_the_age(list(rows), now, max_age)
    if alive and sum(r.size_bytes for r in alive) > cap_bytes:
        newest = max(alive, key=lambda r: r.last_used_at).base_key
        by_use = sorted(alive, key=lambda r: r.last_used_at)
        older = [r for r in by_use if r.base_key != newest]
        alive = _drop_until_under_cap(older, alive, drop, cap_bytes)
        _drop_until_under_cap(by_use, alive, drop, cap_bytes)
    return drop


@dataclass(frozen=True)
class OrphanPlan:
    copies: tuple[str, ...] = ()
    builds: tuple[str, ...] = ()
    seeds: tuple[str, ...] = ()
    bases: tuple[str, ...] = ()
    rows_without_database: tuple[str, ...] = ()
    dead_runs: tuple[str, ...] = ()


def run_is_dead(
    run: RunRow, *, now: datetime, host: str, pid_alive: Callable[[int], bool], stale: timedelta
) -> bool:
    """A run on this host is dead when its process is gone, alive when it is there (a long run that made no
    copy lately is not stale); a run on another host is dead when its heartbeat is older than ``stale``."""
    if run.host == host:
        return not pid_alive(run.pid)
    return now - run.heartbeat_at > stale


def prune_cap_bytes(
    cap_bytes: float,
    runs: Iterable[RunRow],
    *,
    on_start: bool,
    now: datetime,
    host: str,
    pid_alive: Callable[[int], bool],
    stale: timedelta = RUN_STALE,
) -> float:
    """The cap a prune applies. At a server start (``on_start``) with a live run in ``seed_runs`` only the age
    rule applies (no cap): evicting a schema by size under a wave that is running would pull its seeds away.
    ``make test-seed-prune`` keeps the cap."""
    if on_start and any(
        not run_is_dead(r, now=now, host=host, pid_alive=pid_alive, stale=stale) for r in runs
    ):
        return float('inf')
    return cap_bytes


def select_orphans(
    *,
    databases: Iterable[str],
    entries: Iterable[str],
    base_keys: Iterable[str],
    runs: Mapping[str, RunRow],
    now: datetime,
    host: str,
    pid_alive: Callable[[int], bool],
    run_stale: timedelta = RUN_STALE,
    build_stale: timedelta = BUILD_STALE,
) -> OrphanPlan:
    """What the sweep drops: copies of dead or unknown runs, builds older than ``build_stale``, seed
    databases with no registry row, bases no entry stands on, and registry rows whose database is gone."""
    names = list(databases)
    named = set(entries)
    live_bases = {key[:16] for key in base_keys}
    dead = {
        run_id
        for run_id, run in runs.items()
        if run_is_dead(run, now=now, host=host, pid_alive=pid_alive, stale=run_stale)
    }
    copies, builds, seeds, bases = [], [], [], []
    for name in names:
        if (m := _NAME_COPY.match(name)) and (m['run'] not in runs or m['run'] in dead):
            copies.append(name)
        elif (m := _NAME_BUILD.match(name)) and (
            now.timestamp() - int(m['epoch']) > build_stale.total_seconds()
        ):
            builds.append(name)
        elif _NAME_SEED.match(name) and name not in named:
            seeds.append(name)
        elif (m := _NAME_BASE.match(name)) and m['key'] not in live_bases:
            bases.append(name)
    present = set(names)
    return OrphanPlan(
        copies=tuple(copies),
        builds=tuple(builds),
        seeds=tuple(seeds),
        bases=tuple(bases),
        rows_without_database=tuple(sorted(named - present)),
        dead_runs=tuple(sorted(dead)),
    )


def crash_recovered(
    *, postmaster_start: datetime, stats_reset: datetime | None, has_entries: bool
) -> bool:
    """Whether the server started from an unclean shutdown. PostgreSQL resets every cumulative statistic
    when it does, and keeps them across a clean one
    (https://www.postgresql.org/docs/18/monitoring-stats.html), so a ``stats_reset`` not older than the
    start of the postmaster, beside entries written before it, means a recovery. A missing reset time
    with entries counts as one: the rule fails closed."""
    if not has_entries:
        return False
    return stats_reset is None or stats_reset >= postmaster_start


def advisory_key(name: str) -> int:
    """A signed 64-bit key for ``pg_advisory_lock``, from a name."""
    return int.from_bytes(hashlib.sha256(name.encode()).digest()[:8], 'big', signed=True)


def lock_parts(key: int) -> tuple[int, int]:
    """``(classid, objid)`` as ``pg_locks`` shows a bigint advisory key (high and low 32 bits)."""
    return (key >> 32) & 0xFFFFFFFF, key & 0xFFFFFFFF


def acquire(
    try_lock: Callable[[], bool],
    *,
    deadline_s: float = LOCK_DEADLINE_S,
    poll_s: float = LOCK_POLL_S,
    clock: Callable[[], float] = time.monotonic,
    sleep: Callable[[float], None] = time.sleep,
) -> bool:
    """Try a lock until it is held or ``deadline_s`` has passed; one try is always made."""
    deadline = clock() + deadline_s
    while True:
        if try_lock():
            return True
        if clock() >= deadline:
            return False
        sleep(poll_s)


def retry_in_use[T](
    action: Callable[[], T],
    *,
    tries: int = IN_USE_TRIES,
    pause_s: float = IN_USE_PAUSE_S,
    sleep: Callable[[float], None] = time.sleep,
) -> T:
    """Run ``action``, trying again when PostgreSQL says the database is in use (SQLSTATE 55006: a
    closed client's backend may not have exited yet), at most ``tries`` times in all."""
    for attempt in range(1, tries + 1):
        try:
            return action()
        except psycopg.errors.ObjectInUse:
            if attempt == tries:
                raise
            sleep(pause_s)
    msg = 'tries must be at least 1'
    raise ValueError(msg)
