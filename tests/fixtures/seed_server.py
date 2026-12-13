"""The seed server for local db runs: its URL, its status and its reset.

The server is the ``seed-pg`` service of ``docker/test/compose.seed.yml`` (started by ``make
test-seed-server``, always under ``docker compose -p op-test-seed``). It holds the cached seed databases
the db tier copies (plan ``docs/design/db_test_speed_plan.md``, sections 5.3 and 5.4). Nothing here starts
a container; ``reset`` deletes no file, it only drops databases and empties the registry through SQL.

    python -m tests.fixtures.seed_server url | status | reset
"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
from collections.abc import Callable
from typing import TYPE_CHECKING, Any

import psycopg
from psycopg import sql

from tests.fixtures.postgres import _PASSWORDS, POSTGRES_IMAGE


if TYPE_CHECKING:
    from collections.abc import Sequence


PORT_ENV = 'OP_TEST_SEED_SERVER_PORT'
DEFAULT_PORT = '4620'
CONTAINER = 'op-test-seed-pg'
REGISTRY_DB = 'op_seed_registry'
REGISTRY_TABLES = ('seed_cache_entries', 'seed_runs')
_CONNECT_TIMEOUT_S = 5
_DOCKER_TIMEOUT_S = 30

Connect = Callable[[str, str], Any]
"""``connect(url, dbname)``: an autocommit connection to ``dbname`` on the server ``url`` names."""
DockerId = Callable[[str], str]
"""``docker_id('container' | 'image')``: the image id of the running seed container or of ``POSTGRES_IMAGE``."""


def url() -> str:
    port = os.environ.get(PORT_ENV, DEFAULT_PORT)
    return f'postgresql://op_super:{_PASSWORDS["super"]}@127.0.0.1:{port}/postgres'


def _connect(server_url: str, dbname: str) -> psycopg.Connection[Any]:
    conninfo = psycopg.conninfo.make_conninfo(
        server_url, dbname=dbname, connect_timeout=_CONNECT_TIMEOUT_S
    )
    return psycopg.connect(conninfo, autocommit=True)


def _docker_id(what: str) -> str:
    argv = {
        'container': ['docker', 'inspect', '--format', '{{.Image}}', CONTAINER],
        'image': ['docker', 'image', 'inspect', '--format', '{{.Id}}', POSTGRES_IMAGE],
    }[what]
    done = subprocess.run(
        argv, capture_output=True, text=True, timeout=_DOCKER_TIMEOUT_S, check=False
    )  # fixed argv
    return done.stdout.strip() or f'(unavailable: {done.stderr.strip() or "no output"})'


def _gib(size: int) -> str:
    return f'{size / 2**30:.1f} GiB'


def status(connect: Connect = _connect, docker_id: DockerId = _docker_id) -> str:
    """The cache size and entry count, and the image ids of the running container and the current tag.

    A mismatch of the two ids means the persistent cache is refused for a run (plan 5.3, "The base key").
    """
    with connect(url(), REGISTRY_DB) as conn:
        row = conn.execute(
            'SELECT count(*), coalesce(sum(size_bytes), 0) FROM seed_cache_entries'
        ).fetchone()
    count, size = (row[0], int(row[1])) if row else (0, 0)
    running, current = docker_id('container'), docker_id('image')
    verdict = (
        'images match'
        if running == current
        else 'MISMATCH: the persistent cache is refused until they agree'
    )
    return '\n'.join(
        [
            f'entries: {count}',
            f'cache size: {_gib(size)}',
            f'running container image: {running}',
            f'{POSTGRES_IMAGE} image: {current}',
            verdict,
        ]
    )


def reset(connect: Connect = _connect) -> list[str]:
    """Drop every ``op_seed_*`` and ``op_t_*`` database except the registry, then empty the registry.

    Only SQL runs; no file is deleted (removing the cache folder is an owner-run clean-up).
    """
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


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    parser.add_argument('command', choices=('url', 'status', 'reset'))
    args = parser.parse_args(argv)
    try:
        if args.command == 'url':
            print(url())
        elif args.command == 'status':
            print(status())
        else:
            dropped = reset()
            print(f'dropped {len(dropped)} databases, registry emptied')
    except psycopg.Error as exc:
        print(f'seed server unreachable ({url().split("@")[1]}): {exc}', file=sys.stderr)
        return 1
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
