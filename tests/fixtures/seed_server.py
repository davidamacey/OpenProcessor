"""The seed server for local db runs: its URL, its status and its reset.

The server is the ``seed-pg`` service of ``docker/test/compose.seed.yml`` (started by ``make
test-seed-server``, always under ``docker compose -p op-test-seed``). It holds the cached seed databases
the db tier copies (plan ``docs/design/db_test_speed_plan.md``, sections 5.3 and 5.4). Nothing here starts
a container; ``reset`` deletes no file, it only drops databases and empties the registry through SQL.

    PYTHONPATH=tests python -m fixtures.seed_server url | status | reset | prune | forget-unclean DATA_DIR

``prune`` is ``make test-seed-prune``: it drops what is past the age limit (and, over the cap, what the next
run will not use), sweeps the orphans and checkpoints. ``forget-unclean`` is the first step of ``make
test-seed-server``: the server runs without ``fsync`` and ``full_page_writes``, which is safe against a crash
of PostgreSQL but not of the operating system
(https://www.postgresql.org/docs/18/non-durability.html), so a data folder whose server stopped without
finishing its shutdown is emptied, never reused.
"""

from __future__ import annotations

import argparse
import os
import shutil
import sys
import uuid
from collections.abc import Callable
from pathlib import Path
from typing import TYPE_CHECKING, Any

import psycopg
from fixtures.postgres import _PASSWORDS, POSTGRES_IMAGE
from fixtures.seed_cache import DEFAULT_CACHE_GB, SEED_CONTAINER, docker_image_ids, server_reachable
from fixtures.seed_janitor import CacheJanitor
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
    """The cache size and entry count, and the image ids of the running container and the current tag.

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


def prune() -> str:
    """The clean-up between rounds, through the janitor the runs use (the same locks, the same rules)."""
    janitor = CacheJanitor(
        lambda dbname: psycopg.conninfo.make_conninfo(
            url(), dbname=dbname, connect_timeout=_CONNECT_TIMEOUT_S
        ),
        f'prune-{uuid.uuid4().hex[:8]}',
        cap_gb=DEFAULT_CACHE_GB,
    )
    janitor.ensure_registry()
    return janitor.prune().summary()


DATA_DIR_NAME = 'test-seed-pg'
_PID_FILES = ('postmaster.pid', '*/postmaster.pid', '*/*/postmaster.pid')
"""Where the image's data directory keeps its pid file under the bind mount (``<version>/docker`` for 18)."""


def forget_unclean(
    data_dir: Path, *, reachable: Callable[[str], bool] = server_reachable
) -> list[str]:
    """Empty the data folder when its server stopped without finishing its shutdown; return what it found.

    PostgreSQL removes ``postmaster.pid`` at the end of a shutdown, so one left in the folder of a server
    that does not answer means a kill, a crash or a power loss. Callers run this only for a stopped
    container; a server that answers is never touched. The folder itself stays (it is a bind mount)."""
    if data_dir.name != DATA_DIR_NAME:
        msg = f'refusing to empty {data_dir}: the seed data folder is named {DATA_DIR_NAME}'
        raise ValueError(msg)
    if not data_dir.is_dir() or reachable(url()):
        return []
    found = sorted({str(f) for pattern in _PID_FILES for f in data_dir.glob(pattern)})
    if not found:
        return []
    for child in data_dir.iterdir():
        if child.is_dir() and not child.is_symlink():
            shutil.rmtree(child)
        else:
            child.unlink()
    return found


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    parser.add_argument('command', choices=('url', 'status', 'reset', 'prune', 'forget-unclean'))
    parser.add_argument(
        'data_dir', nargs='?', type=Path, help='forget-unclean: the seed data folder'
    )
    args = parser.parse_args(argv)
    try:
        if args.command == 'url':
            print(url())
        elif args.command == 'status':
            print(status())
        elif args.command == 'prune':
            print(prune())
        elif args.command == 'forget-unclean':
            if args.data_dir is None:
                parser.error('forget-unclean needs the data folder')
            found = forget_unclean(args.data_dir)
            print(
                f'the server stopped without finishing its shutdown ({found[0]}): emptied {args.data_dir}'
                if found
                else 'the seed data folder is clean'
            )
        else:
            dropped = reset()
            print(f'dropped {len(dropped)} databases, registry emptied')
    except psycopg.Error as exc:
        print(f'seed server unreachable ({url().split("@")[1]}): {exc}', file=sys.stderr)
        return 1
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
