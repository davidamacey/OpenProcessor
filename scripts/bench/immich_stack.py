#!/usr/bin/env python3
"""The throwaway Immich stack that builds the source of the chapter 9 Immich import row (lane K2).

No machine learning, no GPU: the server, its Postgres and Valkey, bound to loopback. Four steps, each its own
subcommand, so the runner starts nothing it did not ask for:

    python scripts/bench/immich_stack.py write --dir DIR --immich-repo PATH_TO_IMMICH_CHECKOUT [--port 2293]
    python scripts/bench/immich_stack.py up --dir DIR [--project immich-c9imp]
    python scripts/bench/immich_stack.py bootstrap --dir DIR --base-url http://127.0.0.1:2293/api
    python scripts/bench/immich_stack.py down --dir DIR [--project immich-c9imp]

``write`` renders the stack folder's ``compose.yml`` from the release's own compose file (read from the v3.4.2
tag of the Immich checkout with ``git show``): no ``container_name``, no machine-learning service and volume,
the port on ``127.0.0.1``. It writes the folder's ``.env`` (mode 600; a generated database password,
``IMMICH_MACHINE_LEARNING_ENABLED=false``) and keeps an ``.env`` that is already there.
``bootstrap`` signs the admin up, logs in and makes one API key with every permission (Immich v3.4.2 OpenAPI
file: ``POST /auth/admin-sign-up``, ``POST /auth/login``, ``POST /api-keys``); the key goes to the file ``key``
in the stack folder and the admin login to ``admin.json`` beside it, both mode 600 and never printed. ``down`` removes the volumes
(``docker compose down -v``). Then seed it with ``scripts/bench/immich_seed_library.py``.
"""

from __future__ import annotations

import argparse
import json
import os
import secrets
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import httpx
import yaml


RELEASE = 'v3.4.2'
DEFAULT_PORT = 2293
DEFAULT_PROJECT = 'immich-c9imp'
INTERNAL_PORT = 2283
UP_WAIT_SECONDS = 300
COMMAND_TIMEOUT_SECONDS = 900
READY_SECONDS = 120.0
READY_POLL_SECONDS = 2.0
CALL_TIMEOUT_SECONDS = 60.0
ML_SERVICE = 'immich-machine-learning'
ADMIN_EMAIL = 'bench@example.com'
KEY_NAME = 'op-c9-import-row'
PRIVATE = 0o600


def render_compose(upstream: str, port: int, server_image: str | None) -> str:
    """The release's compose file for a bench: no ML, no container names, loopback port.

    ``server_image`` replaces the image name of the server (a locally built or pulled copy); the tag stays
    ``${IMMICH_VERSION}`` from ``.env``."""
    spec: dict[str, Any] = yaml.safe_load(upstream)
    spec.pop('name', None)  # the project name comes from ``-p``
    services: dict[str, dict[str, Any]] = spec['services']
    services.pop(ML_SERVICE)
    spec['volumes'].pop('model-cache')
    if not spec['volumes']:
        del spec['volumes']
    for service in services.values():
        service.pop('container_name', None)
    server = services['immich-server']
    server['ports'] = [f'127.0.0.1:{port}:{INTERNAL_PORT}']
    if server_image:
        server['image'] = f'{server_image}:${{IMMICH_VERSION}}'
    return yaml.safe_dump(spec, sort_keys=False)


def render_env(folder: Path, password: str) -> str:
    return '\n'.join(
        [
            f'UPLOAD_LOCATION={folder / "library"}',
            f'DB_DATA_LOCATION={folder / "postgres"}',
            f'IMMICH_VERSION={RELEASE}',
            f'DB_PASSWORD={password}',
            'DB_USERNAME=postgres',
            'DB_DATABASE_NAME=immich',
            'IMMICH_MACHINE_LEARNING_ENABLED=false',
            'TZ=Etc/UTC',
            '',
        ]
    )


def write_private(path: Path, text: str) -> None:
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, PRIVATE)
    with os.fdopen(fd, 'w') as handle:
        handle.write(text)


def upstream_compose(immich_repo: Path) -> str:
    """The release's compose file out of the v3.4.2 tag of a checkout of the Immich repository."""
    done = subprocess.run(  # nosec B603 B607  fixed argv list, no shell
        ['git', '-C', str(immich_repo), 'show', f'{RELEASE}:docker/docker-compose.yml'],
        check=True,
        capture_output=True,
        text=True,
        timeout=COMMAND_TIMEOUT_SECONDS,
    )
    return done.stdout


def write_stack(folder: Path, immich_repo: Path, port: int, server_image: str | None) -> list[str]:
    """Write ``compose.yml`` and ``.env`` into ``folder``; the names of the files written."""
    folder.mkdir(parents=True, exist_ok=True)
    written = ['compose.yml']
    (folder / 'compose.yml').write_text(
        render_compose(upstream_compose(immich_repo), port, server_image)
    )
    env = folder / '.env'
    if not env.is_file():
        write_private(env, render_env(folder.resolve(), secrets.token_hex(16)))
        written.append('.env')
    return written


def compose_command(folder: Path, project: str, *args: str) -> list[str]:
    return [
        'docker', 'compose', '-p', project,
        '--project-directory', str(folder),
        '-f', str(folder / 'compose.yml'),
        *args,
    ]  # fmt: skip


def run_compose(folder: Path, project: str, *args: str) -> int:
    return subprocess.run(  # nosec B603 B607  fixed argv list, no shell
        compose_command(folder, project, *args), check=False, timeout=COMMAND_TIMEOUT_SECONDS
    ).returncode


def wait_ready(client: httpx.Client, seconds: float = READY_SECONDS) -> None:
    """``GET /server/ping`` until it answers 200; a server that does not within ``seconds`` stops the run."""
    deadline = time.monotonic() + seconds
    while True:
        try:
            if client.get('/server/ping').status_code == httpx.codes.OK:
                return
        except httpx.TransportError:
            pass
        if time.monotonic() >= deadline:
            msg = f'the Immich server did not answer /server/ping within {seconds:.0f} s'
            raise SystemExit(msg)
        time.sleep(READY_POLL_SECONDS)


def bootstrap(client: httpx.Client, folder: Path) -> dict[str, str]:
    """Admin sign-up, login and one all-permission API key; the files written (never their contents)."""
    key_file = folder / 'key'
    if key_file.is_file():
        raise SystemExit(f'{key_file} exists: this stack is already bootstrapped')
    admin_file = folder / 'admin.json'
    login = {'email': ADMIN_EMAIL, 'password': secrets.token_urlsafe(24)}
    client.post('/auth/admin-sign-up', json={**login, 'name': 'Bench'}).raise_for_status()
    write_private(admin_file, json.dumps(login))
    token = client.post('/auth/login', json=login).raise_for_status().json()['accessToken']
    made = client.post(
        '/api-keys',
        json={'name': KEY_NAME, 'permissions': ['all']},
        headers={'Authorization': f'Bearer {token}'},
    ).raise_for_status()
    write_private(key_file, made.json()['secret'] + '\n')
    return {'key': str(key_file), 'admin': str(admin_file)}


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawTextHelpFormatter
    )
    sub = parser.add_subparsers(dest='step', required=True)
    for name in ('write', 'up', 'bootstrap', 'down'):
        step = sub.add_parser(name)
        step.add_argument('--dir', type=Path, required=True, help='the stack folder')
        if name in ('up', 'down'):
            step.add_argument('--project', default=DEFAULT_PROJECT)
    sub.choices['write'].add_argument('--immich-repo', type=Path, required=True)
    sub.choices['write'].add_argument('--port', type=int, default=DEFAULT_PORT)
    sub.choices['write'].add_argument(
        '--server-image', help='the server image name without a tag (default: the release file)'
    )
    sub.choices['bootstrap'].add_argument('--base-url', required=True, help='ends in /api')
    return parser


def main(argv: list[str] | None = None, transport: httpx.BaseTransport | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.step == 'write':
        print(json.dumps(write_stack(args.dir, args.immich_repo, args.port, args.server_image)))
        return 0
    if args.step == 'up':
        return run_compose(
            args.dir, args.project, 'up', '-d', '--wait', '--wait-timeout', str(UP_WAIT_SECONDS)
        )
    if args.step == 'down':
        return run_compose(args.dir, args.project, 'down', '-v')
    with httpx.Client(
        base_url=args.base_url, timeout=CALL_TIMEOUT_SECONDS, transport=transport
    ) as client:
        wait_ready(client)
        print(json.dumps(bootstrap(client, args.dir)))
    return 0


if __name__ == '__main__':
    sys.exit(main())
