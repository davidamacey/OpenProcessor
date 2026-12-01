"""The live harness and its single sign-on overlay are set up for chapter 13's sign-in (offline: compose files are read)."""

from __future__ import annotations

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
