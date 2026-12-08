"""Every default host port is unique across the compose files and comes from the installer's port plan."""

from __future__ import annotations

import re
from pathlib import Path

from compose._helpers import REPO_ROOT, _load_yaml


# Cropwright's port has its own installer step (OP_CROPWRIGHT_PORT), outside the 46xx block.
_OWN_INSTALLER_STEP = {'OP_CROPWRIGHT_PORT'}
_HOST_PORT_RE = re.compile(
    r':\$\{(?P<var>[A-Z0-9_]+):-(?P<default>\d+)\}:\d+$|:(?P<literal>\d+):\d+$'
)
_PLAN_RE = re.compile(r'^\s*"(?P<var>[A-Z0-9_]+) (?P<default>\d+) (?P<tier>\w+)"$', re.MULTILINE)


def _planned() -> dict[str, str]:
    text = (REPO_ROOT / 'setup-openprocessor.sh').read_text(encoding='utf-8')
    block = text.split('PORT_DEFAULTS=(', maxsplit=1)[1].split('\n)', maxsplit=1)[0]
    return {m['var']: m['default'] for m in _PLAN_RE.finditer(block)}


def _published() -> list[tuple[str, str, str | None, str]]:
    """(file, service, env var or None, default host port) of every publish in the root compose files."""
    rows: list[tuple[str, str, str | None, str]] = []
    for path in sorted(Path(REPO_ROOT).glob('docker-compose*.yml')):
        for service, spec in (_load_yaml(path).get('services') or {}).items():
            for entry in spec.get('ports') or []:
                match = _HOST_PORT_RE.search(str(entry))
                assert match, f'{path.name}:{service}: cannot read the host port of {entry!r}'
                rows.append(
                    (path.name, service, match['var'], match['default'] or match['literal'])
                )
    return rows


def test_no_two_services_publish_the_same_default_host_port() -> None:
    owner: dict[str, str] = {}
    clashes: list[str] = []
    for file, service, _var, port in _published():
        if owner.setdefault(port, service) != service:
            clashes.append(f'{port}: {owner[port]} and {service} ({file})')
    assert not clashes, 'default host port published twice:\n' + '\n'.join(clashes)


def test_every_published_port_is_in_the_installer_port_plan() -> None:
    plan = _planned()
    missing: list[str] = []
    for file, service, var, port in _published():
        if var in _OWN_INSTALLER_STEP:
            continue
        if var is None or plan.get(var) != port:
            missing.append(
                f'{file}:{service}: {var or "literal"} default {port} (plan: {plan.get(var or "")})'
            )
    assert not missing, 'host ports outside PORT_DEFAULTS:\n' + '\n'.join(missing)
