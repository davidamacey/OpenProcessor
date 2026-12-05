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


def test_dex_keeps_its_signing_keys_across_a_restart() -> None:
    """The oidc row restarts Dex; memory storage rotates the signing keys and the API then refuses every
    sign-in until its key-set refetch cooldown ends. Dex's sqlite3 storage (https://dexidp.io/docs/configuration/storage/)
    on a volume keeps the keys."""
    config = yaml.safe_load((COMPOSE_DIR / 'dex' / 'config.yaml').read_text(encoding='utf-8'))
    assert config['storage']['type'] == 'sqlite3'
    db = config['storage']['config']['file']
    document = yaml.safe_load((COMPOSE_DIR / 'compose.oidc.yml').read_text(encoding='utf-8'))
    mounts = document['services']['dex']['volumes']
    assert any(str(m).endswith(f':{db.rsplit("/", 1)[0]}') for m in mounts)
    assert any(str(m).startswith('dex-data:') for m in mounts)
    assert 'dex-data' in document['volumes']


def test_the_harness_front_answers_to_the_name_the_api_trusts() -> None:
    """The API believes forwarded headers only from the hosts in ``TRUSTED_FRONTS``; the harness front is named ``front``."""
    from src.core.client_ip import TRUSTED_FRONTS

    document = yaml.safe_load((COMPOSE_DIR / 'compose.yml').read_text(encoding='utf-8'))
    aliases = document['services']['front']['networks']['verify_net']['aliases']
    assert set(aliases) & set(TRUSTED_FRONTS)
