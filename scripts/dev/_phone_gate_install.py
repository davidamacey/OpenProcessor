"""The server side of a phone gate run, on the host of the install: the account file the phone's person signs in with,
the addresses the install gives a phone, the server taken away and brought back, and the two ssh forwards that carry
both addresses to the build host.

The install is never published: the Mac reaches it at ``https://localhost:PORT`` through ``ssh -R`` listeners bound
to its loopback (https://man.openbsd.org/ssh#R, ``ExitOnForwardFailure`` https://man.openbsd.org/ssh_config). The
addresses are a compose override file of the run, so nothing in the install is edited
(https://docs.docker.com/compose/how-tos/multiple-compose-files/merge/: a service's ``environment`` beats its
``env_file``). The account's password travels in a file of mode 600 only: never in an argument, never in a log line.
"""

from __future__ import annotations

import contextlib
import importlib.util
import json
import os
import subprocess  # nosec B404  fixed argument lists, no shell
import tempfile
import time
from pathlib import Path
from typing import TYPE_CHECKING, Any, Final


if TYPE_CHECKING:
    from collections.abc import Iterator


REPO: Final = Path(__file__).resolve().parents[2]
UPLOAD_SERVICE: Final = 'phone-upload'
UPLOAD_CONTAINER_PORT: Final = 4617
# The install's own compose files, as the round runs them (scripts/lib/compose_files.sh).
COMPOSE: Final = """set -eu
source scripts/lib/compose_files.sh
dir=$1 project=$2 override=$3
shift 3
compose_file_args "$dir"
compose_env_file_args "$dir"
[[ -z $override ]] || COMPOSE_FILE_ARGS+=(-f "$override")
exec docker compose -p "$project" "${COMPOSE_ENV_FILE_ARGS[@]}" --project-directory "$dir" "${COMPOSE_FILE_ARGS[@]}" "$@"
"""
# The caller's own settings of these would replace the install's.
CALLER_ONLY: Final = ('OP_SECRETS_DIR', 'COMPOSE_PROFILES', 'COMPOSE_FILE', 'COMPOSE_ENV_FILES')


class GateError(RuntimeError):
    """The server side of the run could not be made ready; the message holds no secret."""


def _run(argv: list[str], timeout_s: float, env: dict[str, str] | None = None) -> str:
    done = subprocess.run(  # nosec B603  fixed argument list, no shell
        argv,
        cwd=REPO,
        env=env,
        capture_output=True,
        text=True,
        timeout=timeout_s,
        check=False,
    )
    if done.returncode != 0:
        said = (done.stderr or done.stdout).strip()[-600:]
        raise GateError(f'{" ".join(argv[:1])} failed with {done.returncode}: {said}')
    return done.stdout


def _write_private(path: Path, content: bytes) -> None:
    """``content`` in a file only this user can read, from the moment it exists."""
    handle = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    with os.fdopen(handle, 'wb') as file:
        os.fchmod(handle, 0o600)
        file.write(content)


def write_account(install: Path, keys: Path, base_url: str, out: Path) -> None:
    """``account.json`` and the CA it names (``phone/e2e/server.py`` reads them), from the files the round made for
    the install's owner (``round_owner_key.py``)."""
    out.mkdir(mode=0o700, parents=True, exist_ok=True)
    out.chmod(0o700)
    account = {
        'base_url': base_url,
        'email': (keys / 'owner.email').read_text(encoding='utf-8').strip(),
        'password': (keys / 'owner.password').read_text(encoding='utf-8').strip(),
        'ca': 'ca.pem',
    }
    _write_private(out / 'ca.pem', (install / 'secrets' / 'tls-ca' / 'ca.pem').read_bytes())
    _write_private(out / 'account.json', json.dumps(account).encode())


class Install:
    """One installed stack, addressed through its own compose files."""

    def __init__(self, directory: Path, project: str) -> None:
        self.directory, self.project = directory.resolve(), project

    def compose(self, *args: str, override: Path | None = None, timeout_s: float = 600) -> str:
        env = {k: v for k, v in os.environ.items() if k not in CALLER_ONLY}
        head = ['bash', '-c', COMPOSE, 'bash', str(self.directory), self.project]
        return _run([*head, str(override or ''), *args], timeout_s, env)

    def python_service(self) -> str:
        """The service that runs the Python API (``api`` on the home layout)."""
        script = 'source scripts/lib/compose_files.sh; compose_python_service "$1"'
        return _run(['bash', '-c', script, 'bash', str(self.directory)], 60).strip()

    def upload_port(self) -> int:
        said = self.compose('port', UPLOAD_SERVICE, str(UPLOAD_CONTAINER_PORT), timeout_s=60)
        port = said.strip().rsplit(':', 1)[-1]
        if not port.isdigit():
            raise GateError(f'the install publishes no {UPLOAD_SERVICE} port')
        return int(port)


class ServerSwitch:
    """Takes the API and the upload service away and brings them back; a second ``down`` or ``up`` in a row does
    nothing."""

    def __init__(self, install: Install, service: str) -> None:
        self.install, self.services = install, (service, UPLOAD_SERVICE)
        self.is_down = False

    def down(self) -> None:
        if not self.is_down:
            self.is_down = True  # before the call: one that was interrupted half way is undone too
            self.install.compose('stop', '--timeout', '10', *self.services, timeout_s=300)
            print('phone gate: server stopped', flush=True)

    def up(self) -> None:
        if self.is_down:
            self.install.compose('start', *self.services, timeout_s=600)
            self.is_down = False
            print('phone gate: server started', flush=True)


@contextlib.contextmanager
def phone_addresses(
    install: Install, service: str, server_url: str, upload_url: str, waits: Any
) -> Iterator[None]:
    """While inside, the install gives a phone these two addresses. ``waits()`` says whether to wait for the server
    to be healthy on the way out (not when the run was interrupted)."""
    environment = {'OP_PUBLIC_URL': server_url, 'OP_PHONE_UPLOAD_PUBLIC_URL': upload_url}
    up = ('up', '-d', '--no-deps', '--no-build', '--timeout', '10')
    wait = ('--wait', '--wait-timeout', '600')
    with tempfile.TemporaryDirectory(prefix='opg-') as folder:
        override = Path(folder) / 'phone-gate.json'  # compose reads JSON as YAML
        override.write_text(json.dumps({'services': {service: {'environment': environment}}}))
        try:
            install.compose(*up, *wait, service, override=override, timeout_s=900)
            yield
        finally:
            install.compose(*up, *(wait if waits() else ()), service, timeout_s=900)
            print('phone gate: the install has its own addresses again', flush=True)


@contextlib.contextmanager
def forwards(host: str, ports: list[int]) -> Iterator[None]:
    """While inside, ``localhost:PORT`` on ``host`` is ``localhost:PORT`` here, for each port."""
    # not under TMPDIR, which a round puts deep under its own folder: a Unix socket path holds 107 bytes
    short = os.environ.get('XDG_RUNTIME_DIR') or '/tmp'  # nosec B108  mkdtemp makes a private folder in it
    with tempfile.TemporaryDirectory(prefix='opg-', dir=short) as folder:
        socket, errors = Path(folder) / 's', Path(folder) / 'ssh.log'
        command = ['ssh', '-f', '-N', '-M', '-S', str(socket)]
        for option in (
            'ExitOnForwardFailure=yes',
            'BatchMode=yes',
            'ConnectTimeout=15',
            'ServerAliveInterval=30',
            'ServerAliveCountMax=4',
        ):
            command += ['-o', option]
        for port in ports:
            command += ['-R', f'localhost:{port}:127.0.0.1:{port}']
        # -f leaves a process behind that keeps the descriptors it was given: a pipe would never close
        with errors.open('wb') as said:
            done = subprocess.run(  # nosec B603  fixed argument list, no shell
                [*command, host],
                stdin=subprocess.DEVNULL,
                stdout=subprocess.DEVNULL,
                stderr=said,
                timeout=60,
                check=False,
            )
        if done.returncode != 0:
            raise GateError(
                f'ssh forwards to {host} failed: {errors.read_text(errors="replace")[-400:]}'
            )
        try:
            yield
        finally:
            subprocess.run(  # nosec B603 B607  fixed argument list, no shell
                ['ssh', '-S', str(socket), '-O', 'exit', host],
                capture_output=True,
                timeout=30,
                check=False,
            )


def _gate_server(account: Path) -> Any:
    """``phone/e2e/server.py`` (standard library only: it also runs on the Mac) signed in with the account."""
    spec = importlib.util.spec_from_file_location('phone_gate_server', REPO / 'phone/e2e/server.py')
    if spec is None or spec.loader is None:
        raise GateError('phone/e2e/server.py could not be loaded')
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    server = module.Server(account)
    server.sign_in()
    return server


def check_served_addresses(account: Path, upload_url: str) -> None:
    """The install gives a phone the two forwarded addresses, asked over them: a run against any other address would
    fail an hour later, on the Mac."""
    server = _gate_server(account)
    slug = 'phone-probe-' + time.strftime('%m%d-%H%M%S')
    server.make_library(slug, f'Phone probe {slug}')
    served = (
        server.call('GET', server.library(slug) + '/phone/connect')['server_url'],
        server.call('GET', server.library(slug) + '/phone/config')['upload_base_url'],
    )
    if served[0] != server.base or not served[1].startswith(upload_url + '/'):
        raise GateError(f'the install gives a phone {served}, not {server.base} and {upload_url}')
