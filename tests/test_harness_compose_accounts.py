"""The live harness and its single sign-on overlay are set up for chapter 13's sign-in (offline: compose files are read)."""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any

import yaml


COMPOSE_DIR = Path(__file__).resolve().parents[1] / 'docker' / 'test'


def _service_env(name: str, service: str) -> dict[str, Any]:
    document = yaml.safe_load((COMPOSE_DIR / name).read_text(encoding='utf-8'))
    return dict(document['services'][service]['environment'])


def test_the_harness_api_lets_the_live_origin_through() -> None:
    """The live clients send ``Origin: http://localhost:<VERIFY_API_PORT>`` with their sign-in; the CSRF
    rule and CORS accept only the loopback ports ``OP_LOOPBACK_PORTS`` names (default 4603 and 5184)."""
    ports = str(_service_env('compose.yml', 'api').get('OP_LOOPBACK_PORTS', ''))
    assert '${VERIFY_API_PORT:-14701}' in ports.split(',')


def test_the_oidc_overlay_allows_the_plain_http_issuer_of_dex() -> None:
    """Dex is ``http://dex:5556/dex`` on the compose network; a plain-http issuer is refused unless allowed."""
    env = _service_env('compose.oidc.yml', 'api')
    assert env['OP_OIDC_ISSUER'].startswith('http://')
    assert str(env.get('OP_OIDC_ALLOW_HTTP')).lower() == 'true'


def test_the_harness_makes_the_service_key_files_before_the_stack_mounts_them() -> None:
    """A bind mount of a missing file makes a root-owned directory; the init creates each file (the keys
    are written into them by ``scripts.admin.service_keys``)."""
    from src.services.accounts.service_keys import SERVICE_KEY_SCOPES

    document = yaml.safe_load((COMPOSE_DIR / 'compose.yml').read_text(encoding='utf-8'))
    script = ' '.join(document['services']['verify-data-init']['entrypoint'])
    made = re.search(r'for n in ([^;]+); do : > /verify-data/secrets/service_keys/', script)
    assert made is not None
    assert sorted(made.group(1).split()) == sorted(SERVICE_KEY_SCOPES)
