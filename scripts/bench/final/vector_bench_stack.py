"""The docker side of ``vector_bench.py``: one Postgres arm's container on NVMe, up and down.

Each arm runs in the ``vecdb`` compose project (``docker/bench/vectordb/compose.yml`` plus the
``compose.nvme.yml`` overlay) with its data folder below ``--data-dir``, never on the root disk.
The folder belongs to uid 999 (the postgres user of both images), so it is created and emptied by
a one-off container of the pgvector image instead of with ``sudo``.
"""

from __future__ import annotations

import os
import subprocess  # nosec B404  fixed argv lists, no shell
import sys
import time
from pathlib import Path
from typing import Final


_REPO_ROOT = Path(__file__).resolve().parents[3]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from scripts.bench.vectordb.hostinfo import PROJECT


COMPOSE_DIR: Final = _REPO_ROOT / 'docker/bench/vectordb'
COMPOSE_STEP_TIMEOUT_S: Final = 1800  # a first vchord build downloads and checks the package
READY_TIMEOUT_S: Final = 300
POSTGRES_UID: Final = 999
HELPER_IMAGE: Final = 'pgvector/pgvector:0.8.7-pg18-trixie@sha256:ab49524d18df7200b74ac9a475e1db6297fc1eb57da4c214c63d10ecc4b754fa'
"""Any image with sh, rm and chown; this one is the pgvector arm's own, so it is pulled anyway."""


class StackError(RuntimeError):
    """The container could not be prepared, started or reached."""


def on_root_disk(path: Path, root: Path = Path('/')) -> bool:
    """True when ``path`` (or its nearest existing parent) is on the same device as ``root``."""
    probe = path.resolve()
    while not probe.exists():
        probe = probe.parent
    return probe.stat().st_dev == root.stat().st_dev


def compose_argv(*args: str) -> list[str]:
    return [
        'docker',
        'compose',
        '-p',
        PROJECT,
        '-f',
        str(COMPOSE_DIR / 'compose.yml'),
        '-f',
        str(COMPOSE_DIR / 'compose.nvme.yml'),
        *args,
    ]


def _run(argv: list[str], data_dir: Path) -> None:
    env = {**os.environ, 'VECDB_DATA_DIR': str(data_dir)}
    try:
        subprocess.run(  # nosec B603  fixed argv list, no shell
            argv,
            check=True,
            capture_output=True,
            text=True,
            timeout=COMPOSE_STEP_TIMEOUT_S,
            env=env,
        )
    except subprocess.CalledProcessError as exc:
        raise StackError(f'{" ".join(argv[:6])}: {exc.stderr.strip()[-500:]}') from exc


def _as_root(folder: Path, script: str, data_dir: Path) -> None:
    """Run a shell snippet as root in a one-off container with ``folder`` at /d."""
    _run(
        [
            'docker',
            'run',
            '--rm',
            '--user',
            'root',
            '--entrypoint',
            'sh',
            '-v',
            f'{folder}:/d',
            HELPER_IMAGE,
            '-c',
            script,
        ],
        data_dir,
    )


def prepare_folder(data_dir: Path, folder: str) -> Path:
    path = data_dir / folder
    path.mkdir(parents=True, exist_ok=True)
    _as_root(path, f'rm -rf /d/* /d/.[!.]* && chown {POSTGRES_UID}:{POSTGRES_UID} /d', data_dir)
    return path


def wait_ready(endpoint: str, timeout_s: float = READY_TIMEOUT_S) -> None:
    import psycopg

    host, _, port = endpoint.partition(':')
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        try:
            psycopg.connect(
                host=host,
                port=int(port),
                user='postgres',
                password='bench',  # nosec B106  credential of the throwaway benchmark container
                dbname='bench',
                connect_timeout=5,
            ).close()
            return
        except psycopg.OperationalError:
            time.sleep(3)
    raise StackError(f'{endpoint} did not answer within {timeout_s:.0f} s')


def up(data_dir: Path, service: str, folder: str, endpoint: str) -> None:
    prepare_folder(data_dir, folder)
    _run(compose_argv('--profile', service, 'up', '-d', '--build', service), data_dir)
    wait_ready(endpoint)


def down(data_dir: Path, service: str, folder: str) -> None:
    _run(compose_argv('--profile', service, 'down', '-v'), data_dir)
    prepare_folder(data_dir, folder)
