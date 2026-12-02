"""``pg_dump`` and ``pg_restore`` of the test server's own major version, for the tests that dump and restore.

The PostgreSQL 18 client tools are in the server's image, so a test server that is a testcontainers container
runs them there (``docker exec``): the host needs no client of any version. The dump goes into and out of the
container as a tar archive (Docker Engine API, ``PUT/GET /containers/{id}/archive``), and a client inside the
container reaches the server on ``localhost:5432``. A server named by ``OP_TEST_DATABASE_URL`` has no container: the
tools of the host's PATH run instead, as before.

The product's own restore (``dump_restore._run_pg_restore``) starts ``pg_restore`` through ``subprocess.run``.
:func:`use_server_tools` swaps that module's ``subprocess`` for one whose ``run`` executes the same command in the
container, so the product code under test is the code that runs in production; only where the tool executes moves.
"""

from __future__ import annotations

import io
import os
import subprocess
import tarfile
import types
import uuid
from pathlib import Path, PurePosixPath
from typing import TYPE_CHECKING, Any

from src.services.backup import dump_restore


if TYPE_CHECKING:
    from collections.abc import Sequence

    import pytest
    from fixtures.postgres import PgServer

SCRATCH = PurePosixPath('/tmp')  # nosec B108  inside the throwaway test container, not the host
HOST_IN_CONTAINER = 'localhost'
PORT_IN_CONTAINER = '5432'
TIMEOUT_EXIT = 124  # ``timeout`` exits 124 when it had to stop the command
TIMEOUT_S = 300


def _docker(server: PgServer) -> Any:
    return server.container.get_wrapped_container()


def _exec(
    server: PgServer, command: Sequence[str], env: dict[str, str], timeout_s: float
) -> subprocess.CompletedProcess[bytes]:
    """Run ``command`` in the server's container, as the host's ``subprocess.run`` would run it."""
    limited = ['timeout', str(max(1, int(timeout_s))), *command]
    result = _docker(server).exec_run(limited, environment=env, demux=True)
    stdout, stderr = result.output
    if result.exit_code == TIMEOUT_EXIT:
        raise subprocess.TimeoutExpired(list(command), timeout_s)
    return subprocess.CompletedProcess(
        list(command), result.exit_code, stdout or b'', stderr or b''
    )


def _put(server: PgServer, source: Path) -> PurePosixPath:
    """Copy ``source`` into the container's scratch folder and return its path there."""
    name = f'{uuid.uuid4().hex}-{source.name}'
    data = io.BytesIO()
    with tarfile.open(fileobj=data, mode='w') as archive:
        archive.add(source, arcname=name)
    if not _docker(server).put_archive(str(SCRATCH), data.getvalue()):
        msg = f'the container refused {source.name}'
        raise RuntimeError(msg)
    return SCRATCH / name


def _get(server: PgServer, inside: PurePosixPath, target: Path) -> None:
    """Copy a file of the container to ``target``."""
    stream, _stat = _docker(server).get_archive(str(inside))
    data = io.BytesIO(b''.join(stream))
    with tarfile.open(fileobj=data) as archive:
        member = archive.extractfile(inside.name)
        if member is None:
            msg = f'{inside} is not a file'
            raise RuntimeError(msg)
        target.write_bytes(member.read())


def _remove(server: PgServer, *paths: PurePosixPath) -> None:
    _docker(server).exec_run(['rm', '-f', *map(str, paths)])


def dump(server: PgServer, database: str, target: Path) -> Path:
    """A custom-format ``pg_dump`` of ``database`` at ``target``."""
    arguments = ['--username', server.super_user, '--dbname', database, '--format=custom']
    if server.container is None:
        env = {**os.environ, 'PGPASSWORD': server.super_password}
        subprocess.run(  # nosec B603 B607  fixed argument list, the PostgreSQL client of the test host
            [
                'pg_dump',
                '--host',
                server.host,
                '--port',
                str(server.port),
                *arguments,
                '--file',
                str(target),
            ],
            env=env,
            check=True,
            capture_output=True,
            timeout=TIMEOUT_S,
        )
        return target
    inside = SCRATCH / f'{uuid.uuid4().hex}.dump'
    command = [
        'pg_dump',
        '--host',
        HOST_IN_CONTAINER,
        '--port',
        PORT_IN_CONTAINER,
        *arguments,
        '--file',
        str(inside),
    ]
    done = _exec(server, command, {'PGPASSWORD': server.super_password}, TIMEOUT_S)
    try:
        if done.returncode != 0:
            msg = f'pg_dump exited {done.returncode}: {done.stderr.decode("utf-8", "replace")}'
            raise RuntimeError(msg)
        _get(server, inside, target)
    finally:
        _remove(server, inside)
    return target


def use_server_tools(server: PgServer, monkeypatch: pytest.MonkeyPatch) -> None:
    """Make the product's ``pg_restore`` run in the server's container; do nothing for a server without one."""
    if server.container is None:
        return

    def run(command: Sequence[str], **options: Any) -> subprocess.CompletedProcess[bytes]:
        arguments = list(command)
        arguments[arguments.index('--host') + 1] = HOST_IN_CONTAINER
        arguments[arguments.index('--port') + 1] = PORT_IN_CONTAINER
        # the dump is the command's last argument
        inside = _put(server, Path(arguments[-1]))
        arguments[-1] = str(inside)
        # The password file of the command's environment is a path of the host: the container is told the password
        # itself, as the superuser's the command names.
        env = {
            key: value
            for key, value in options['env'].items()
            if key in {'PGSSLMODE', 'PGCONNECT_TIMEOUT'}
        }
        env['PGPASSWORD'] = server.super_password
        try:
            return _exec(server, arguments, env, options['timeout'])
        finally:
            _remove(server, inside)

    monkeypatch.setattr(
        dump_restore,
        'subprocess',
        types.SimpleNamespace(run=run, TimeoutExpired=subprocess.TimeoutExpired),
    )
