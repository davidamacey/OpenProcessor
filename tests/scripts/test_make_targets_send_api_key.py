"""The `test-*` and `bench-*` make targets, the endpoint test script and the wrk script send the API key.

Without it every route but the probes answers 401, so the first command a person runs would fail."""

from __future__ import annotations

import re
from pathlib import Path


REPO = Path(__file__).resolve().parents[2]
PUBLIC_ROUTES = ('/health', '/live', '/ready')
KEYED = ('$(API_CURL)', 'Authorization: Bearer $$OP_API_KEY')


def _api_targets() -> dict[str, list[str]]:
    targets: dict[str, list[str]] = {}
    current: str | None = None
    for line in (REPO / 'Makefile').read_text(encoding='utf-8').splitlines():
        head = re.match(r'^([A-Za-z0-9_.-]+):(?!=)(.*)$', line)
        if head:
            current = head.group(1)
            targets[current] = [head.group(2)]
        elif line.startswith('\t') and current:
            targets[current].append(line)
    joined = {n: '\n'.join(r).replace('\\\n', ' ').split('\n') for n, r in targets.items()}
    return {n: r for n, r in joined.items() if n.startswith(('test-', 'bench-'))}


def test_every_call_to_a_keyed_route_carries_the_key() -> None:
    bare = []
    for name, recipe in _api_targets().items():
        for line in recipe[1:]:
            if not re.search(r'(^|[\s@])(curl|ab)\s', line):
                continue
            if 'localhost' not in line and 'http://' not in line:
                continue
            if any(route in line for route in PUBLIC_ROUTES):
                continue
            if not any(key in line for key in KEYED):
                bare.append(f'{name}: {line.strip()[:70]}')
    assert not bare, f'calls without the key: {bare}'


def test_every_target_that_calls_a_keyed_route_checks_the_key_first() -> None:
    unguarded = []
    for name, recipe in _api_targets().items():
        body = ' '.join(recipe[1:])
        sends = any(key in body for key in KEYED) or 'detect.lua' in body
        if sends and 'require-api-key' not in recipe[0]:
            unguarded.append(name)
    assert not unguarded, f'targets without the require-api-key prerequisite: {unguarded}'


def test_the_endpoint_script_sends_the_key_on_every_api_call() -> None:
    text = (REPO / 'tests' / 'test_endpoints.sh').read_text(encoding='utf-8')
    bare = [
        ln.strip()
        for ln in text.splitlines()
        if re.search(r'\bcurl\b.*\$(API_URL|url)', ln)
        and 'api_curl' not in ln
        and '/health' not in ln
        and 'curl -sL' not in ln
    ]
    assert not bare, f'curl calls to the API without api_curl: {bare}'


def test_the_wrk_script_reads_the_key_from_the_environment() -> None:
    text = (REPO / 'scripts' / 'bench' / 'wrk' / 'detect.lua').read_text(encoding='utf-8')
    assert 'os.getenv("OP_API_KEY")' in text
    assert 'Authorization' in text
