"""One gate run on the build host, against the install on this one: ``scripts/dev/mac_build.sh`` with the account,
the seed and the last release as its inputs, its lines followed as they come. ``GATE server down`` and ``GATE server
up`` (phone/e2e/ios_gate.py) stop and start the install. However the run ends, the server is up, the install has its
own addresses, the forwards are closed and the account folder is gone.
"""

from __future__ import annotations

import json
import os
import shutil
import signal
import subprocess  # nosec B404  fixed argument lists, no shell
import sys
from dataclasses import dataclass
from typing import TYPE_CHECKING, Final
from urllib.parse import urlsplit

from scripts.dev._phone_gate_install import (
    REPO,
    GateError,
    Install,
    ServerSwitch,
    check_served_addresses,
    forwards,
    phone_addresses,
)


if TYPE_CHECKING:
    from collections.abc import Sequence
    from pathlib import Path
    from types import FrameType


MAC_BUILD: Final = 'scripts/dev/mac_build.sh'
SIGNALS: Final = (signal.SIGTERM, signal.SIGINT, signal.SIGHUP)
CLEANUP_S: Final = 300


@dataclass(frozen=True)
class Run:
    platform: str
    install: Install
    account: Path
    seed: Path
    old: Path
    results: Path
    host: str
    timeout_s: int


class _Interrupted:
    """A signal ends the run through its ``finally`` blocks; a second one does not cut them short."""

    def __init__(self) -> None:
        self.happened = False
        self.before = {sig: signal.signal(sig, self) for sig in SIGNALS}

    def __call__(self, number: int, _: FrameType | None) -> None:
        self.happened = True
        for sig in SIGNALS:
            signal.signal(sig, signal.SIG_IGN)
        raise SystemExit(128 + number)

    def restore(self) -> None:
        for sig, handler in self.before.items():
            signal.signal(sig, handler)


def mac_command(run: Run, ports: Sequence[int]) -> list[str]:
    """The ``mac_build.sh`` call; the command runs from ``<scratch>/src``, so its inputs are ``../inputs/NAME``."""
    command = [MAC_BUILD, '--host', run.host, '--timeout', str(run.timeout_s)]
    command += ['--results', str(run.results)]
    for name, folder in (('account', run.account), ('seed', run.seed), ('old', run.old)):
        command += ['--input', f'{name}={folder}']
    command += [f'r3-{run.platform}-gate', f'phone/{run.platform}/scripts/gate_e2e.sh']
    command += ['--account', '../inputs/account', '--seed', '../inputs/seed']
    command += ['--old', '../inputs/old']
    if run.platform == 'android':
        # the emulator's own loopback is not the Mac's (the simulator's is)
        for port in ports:
            command += ['--reverse', str(port)]
    return command


def follow(child: subprocess.Popen[str], switch: ServerSwitch) -> int:
    """Passes the run's lines on and obeys its server lines, only while the Mac runs the gate: ``mac_build.sh``
    prints the summary again afterwards."""
    running = False
    for line in child.stdout or []:
        sys.stdout.write(line)
        sys.stdout.flush()
        said = line.strip()
        if said.startswith('== run:'):
            running = True
        elif said.startswith('== results to '):
            running = False
        elif running and said == 'GATE server down':
            switch.down()
        elif running and said == 'GATE server up':
            switch.up()
    return child.wait()


def _stop(child: subprocess.Popen[str]) -> None:
    """Ends a run that is still going and waits, bounded, for its own cleanup of the Mac."""
    if child.poll() is None:
        os.killpg(child.pid, signal.SIGTERM)
    try:
        child.communicate(timeout=CLEANUP_S)
    except subprocess.TimeoutExpired:
        os.killpg(child.pid, signal.SIGKILL)
        child.communicate(timeout=30)


def _base_port(account: Path) -> tuple[str, int]:
    base = json.loads(account.read_text(encoding='utf-8'))['base_url']
    parts = urlsplit(base)
    if parts.scheme != 'https' or parts.hostname != 'localhost' or parts.port is None:
        raise GateError(f'the account must name https://localhost:PORT, not {base}')
    return base, parts.port


def run_gate(run: Run) -> int:
    """The exit code of the gate on the Mac."""
    interrupted = _Interrupted()
    child: subprocess.Popen[str] | None = None
    try:
        base, web_port = _base_port(run.account / 'account.json')
        upload_port = run.install.upload_port()
        upload_url = f'https://localhost:{upload_port}'
        ports = [web_port, upload_port]
        service = run.install.python_service()
        switch = ServerSwitch(run.install, service)
        with (
            phone_addresses(
                run.install, service, base, upload_url, lambda: not interrupted.happened
            ),
            forwards(run.host, ports),
        ):
            check_served_addresses(run.account / 'account.json', upload_url)
            child = subprocess.Popen(  # nosec B603  fixed argument list, no shell
                mac_command(run, ports),
                cwd=REPO,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                errors='replace',
                # a group of its own, so that all of it can be ended from here
                start_new_session=True,
            )
            try:
                return follow(child, switch)
            finally:
                switch.up()
                if child.poll() is None:
                    os.killpg(child.pid, signal.SIGTERM)
    finally:
        shutil.rmtree(run.account, ignore_errors=True)
        if child is not None:
            _stop(child)
        interrupted.restore()
