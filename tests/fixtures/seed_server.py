"""The seed server for local db runs: its URL, its status and its reset.

The server is the ``seed-pg`` service of ``docker/test/compose.seed.yml`` (started by ``make
test-seed-server``, always under ``docker compose -p op-test-seed``). It holds the cached seed databases
the db tier copies (plan ``docs/design/db_test_speed_plan.md``, sections 5.3 and 5.4). Nothing here starts
or stops a container; ``reset`` drops databases and empties the registry through SQL.

    PYTHONPATH=tests python -m fixtures.seed_server url | status | reset | prune | live-runs

``prune`` is ``make test-seed-prune``: it drops what is past the age limit (and, over the cap, what the next
run will not use), sweeps the orphans and checkpoints. ``live-runs`` prints the test runs
that still use the server. Its data is in memory, so a new server starts empty.
"""

from __future__ import annotations

import argparse
import os
import socket
import sys
import uuid
from collections.abc import Callable
from typing import TYPE_CHECKING, Any

import psycopg
from fixtures import seed_policy as policy
from fixtures.postgres import _PASSWORDS, POSTGRES_IMAGE
from fixtures.seed_cache import DEFAULT_CACHE_GB, SEED_CONTAINER, docker_image_ids
from fixtures.seed_janitor import CacheJanitor, pid_alive
from psycopg import sql


if TYPE_CHECKING:
    from collections.abc import Sequence


PORT_ENV = 'OP_TEST_SEED_SERVER_PORT'
DEFAULT_PORT = '4620'
REGISTRY_DB = 'op_seed_registry'
REGISTRY_TABLES = ('seed_cache_entries', 'seed_runs')
_CONNECT_TIMEOUT_S = 5

Connect = Callable[[str, str], Any]
"""``connect(url, dbname)``: an autocommit connection to ``dbname`` on the server ``url`` names."""
DockerIds = Callable[[str, str], tuple[str, str]]
"""``docker_ids(container, image)``: the image id of the running seed container and of the current ``image`` tag."""


def url() -> str:
    port = os.environ.get(PORT_ENV, DEFAULT_PORT)
    return f'postgresql://op_super:{_PASSWORDS["super"]}@127.0.0.1:{port}/postgres'


def _connect(server_url: str, dbname: str) -> psycopg.Connection[Any]:
    conninfo = psycopg.conninfo.make_conninfo(
        server_url, dbname=dbname, connect_timeout=_CONNECT_TIMEOUT_S
    )
    return psycopg.connect(conninfo, autocommit=True)


def _gib(size: int) -> str:
    return f'{size / 2**30:.1f} GiB'


def status(connect: Connect = _connect, docker_ids: DockerIds = docker_image_ids) -> str:
    """The cache size and entry count, and what the running container and the current tag
    run (``seed_cache.image_content_id``: layers and start settings, not labels).

    A mismatch of the two ids means the persistent cache is refused for a run (plan 5.3, "The base key").
    """
    with connect(url(), 'postgres') as admin:
        has_registry = (
            admin.execute('SELECT 1 FROM pg_database WHERE datname = %s', (REGISTRY_DB,)).fetchone()
            is not None
        )
    row = None
    if has_registry:
        with connect(url(), REGISTRY_DB) as conn:
            row = conn.execute(
                'SELECT count(*), coalesce(sum(size_bytes), 0) FROM seed_cache_entries'
            ).fetchone()
    count, size = (row[0], int(row[1])) if row else (0, 0)
    running, current = docker_ids(SEED_CONTAINER, POSTGRES_IMAGE)
    verdict = (
        'images match'
        if running == current
        else 'MISMATCH: the persistent cache is refused until they agree'
    )
    return '\n'.join(
        [
            f'entries: {count}',
            *([] if has_registry else ['registry: none yet (no seed built on this server)']),
            f'cache size: {_gib(size)}',
            f'running container image: {running}',
            f'{POSTGRES_IMAGE} image: {current}',
            verdict,
        ]
    )


def reset(connect: Connect = _connect) -> list[str]:
    """Drop every ``op_seed_*`` and ``op_t_*`` database except the registry, then empty the registry."""
    dropped: list[str] = []
    with connect(url(), 'postgres') as admin:
        names = [
            r[0]
            for r in admin.execute(
                r"SELECT datname FROM pg_database WHERE datname LIKE 'op\_seed\_%' OR datname LIKE 'op\_t\_%'"
            ).fetchall()
        ]
        has_registry = REGISTRY_DB in names
        for name in names:
            if name == REGISTRY_DB:
                continue
            ident = sql.Identifier(name)
            admin.execute(sql.SQL('ALTER DATABASE {} IS_TEMPLATE false').format(ident))
            admin.execute(sql.SQL('DROP DATABASE IF EXISTS {} WITH (FORCE)').format(ident))
            dropped.append(name)
    if has_registry:
        with connect(url(), REGISTRY_DB) as registry:
            for table in REGISTRY_TABLES:
                registry.execute(sql.SQL('DELETE FROM {}').format(sql.Identifier(table)))
    return dropped


def prune(*, on_start: bool = False) -> str:
    """The clean-up between rounds, through the janitor the runs use (the same locks, the same rules)."""
    janitor = CacheJanitor(
        lambda dbname: psycopg.conninfo.make_conninfo(
            url(), dbname=dbname, connect_timeout=_CONNECT_TIMEOUT_S
        ),
        f'prune-{uuid.uuid4().hex[:8]}',
        cap_gb=DEFAULT_CACHE_GB,
    )
    janitor.ensure_registry()
    return janitor.prune(on_start=on_start).summary()


def live_runs(connect: Connect = _connect) -> list[str]:
    """The test runs on this server whose process is alive, each as ``run (host, pid)``. The server is taken away only when
    there is none (``scripts/test/stop_seed_server.sh``)."""
    with connect(url(), 'postgres') as admin:
        known = admin.execute(
            'SELECT 1 FROM pg_database WHERE datname = %s', (REGISTRY_DB,)
        ).fetchone()
    if known is None:
        return []
    with connect(url(), REGISTRY_DB) as registry:
        now = registry.execute('SELECT now()').fetchone()[0]
        rows = registry.execute('SELECT run_id, host, pid, heartbeat_at FROM seed_runs').fetchall()
    return [
        f'{run.run_id} ({run.host}, pid {run.pid})'
        for run in (policy.RunRow(*row) for row in rows)
        if not policy.run_is_dead(
            run, now=now, host=socket.gethostname(), pid_alive=pid_alive, stale=policy.RUN_STALE
        )
    ]


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    parser.add_argument('command', choices=('url', 'status', 'reset', 'prune', 'live-runs'))
    parser.add_argument(
        '--on-start',
        action='store_true',
        help='prune: only the age rule while a run is live (the cap is for make test-seed-prune)',
    )
    args = parser.parse_args(argv)
    try:
        if args.command == 'url':
            print(url())
        elif args.command == 'status':
            print(status())
        elif args.command == 'prune':
            print(prune(on_start=args.on_start))
        elif args.command == 'live-runs':
            print('\n'.join(live_runs()))
        else:
            dropped = reset()
            print(f'dropped {len(dropped)} databases, registry emptied')
    except psycopg.Error as exc:
        print(f'seed server unreachable ({url().split("@")[1]}): {exc}', file=sys.stderr)
        return 1
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
