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


def _services(name: str) -> dict[str, Any]:
    return dict(yaml.safe_load((COMPOSE_DIR / name).read_text(encoding='utf-8'))['services'])


def test_the_claims_overlay_points_the_app_at_the_test_provider_and_names_the_quota_claim() -> None:
    """The `oidc_claims` row needs the quota claim configured and the provider's issuer to be the app's."""
    services = _services('compose.oidc-claims.yml')
    env = services['api']['environment']
    assert env['OP_OIDC_ISSUER'] == services['fake-oidc']['environment']['FAKE_OIDC_ISSUER']
    assert env['OP_OIDC_QUOTA_CLAIM'] == 'quota_gib'
    assert str(env['OP_OIDC_ALLOW_HTTP']).lower() == 'true'
    assert env['OP_OIDC_CLIENT_ID'] == services['fake-oidc']['environment']['FAKE_OIDC_CLIENT_ID']
    assert 'ports' not in services['fake-oidc']  # on the compose network only


def test_the_claims_row_asks_for_the_provider_the_overlay_runs() -> None:
    from scripts.bench._accounts_rows_claims import CLIENT_ID, FAKE_BASE

    env = _services('compose.oidc-claims.yml')['fake-oidc']['environment']
    assert env['FAKE_OIDC_ISSUER'].startswith(FAKE_BASE + '/')
    assert env['FAKE_OIDC_CLIENT_ID'] == CLIENT_ID


def test_the_gateway_stand_ins_are_the_services_and_ports_the_gateway_proxies_to() -> None:
    """The row looks for these service names; nginx proxies to the hosts and ports the entrypoint defaults name."""
    from scripts.bench._accounts_rows_ops import GATEWAY_UPSTREAMS

    services = _services('compose.gateway-upstreams.yml')
    assert set(services) == {service for service, _ in GATEWAY_UPSTREAMS.values()}
    entrypoint = (COMPOSE_DIR.parents[1] / 'frontend' / 'docker-entrypoint.sh').read_text(
        encoding='utf-8'
    )
    for name, service in services.items():
        found = re.search(rf'http://{re.escape(name)}:(\d+)', entrypoint)
        assert found is not None, name
        assert service['environment']['FAKE_UPSTREAM_PORT'] == found.group(1)


def test_the_edge_overlay_serves_https_under_the_hostname_on_both_networks_and_gives_a_client_the_second() -> (
    None
):
    services = _services('compose.edge.yml')
    edge = services['cropwright']
    assert edge['environment']['OP_GATEWAY_SUBPATHS'] == 'true'
    assert edge['environment']['API_UPSTREAM'] == 'http://front:8000'
    assert any(str(v).endswith(':/run/secrets/op_tls:ro') for v in edge['volumes'])
    assert set(edge['networks']) == {'verify_net', 'edge_clients'}
    assert all('${OP_GATE_HOSTNAME}' in edge['networks'][n]['aliases'] for n in edge['networks'])
    assert services['probe-client']['networks'] == ['edge_clients']
    assert services['api']['environment']['OP_PUBLIC_URL'].startswith('https://${OP_GATE_HOSTNAME')


def test_the_edge_port_inside_the_container_is_the_one_the_kit_reaches() -> None:
    from scripts.bench._accounts_sources import EDGE_INTERNAL_PORT

    ports = _services('compose.edge.yml')['cropwright']['ports']
    assert all(str(p).endswith(f':{EDGE_INTERNAL_PORT}') for p in ports)
