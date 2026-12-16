"""The live write-path harness (``docker/test``) runs what the product runs: the same front mounts, the same body
limit as the Cropwright edge, the deployment's ingest detector (offline: compose and nginx files are read)."""

from __future__ import annotations

import re
import tomllib
from pathlib import Path
from typing import Any

import yaml


ROOT = Path(__file__).resolve().parents[1]
HARNESS = ROOT / 'docker' / 'test'


def _search(pattern: str, text: str, flags: int = 0) -> str:
    found = re.search(pattern, text, flags)
    assert found, pattern
    return found.group(1)


def _services(path: Path) -> dict[str, Any]:
    return yaml.safe_load(path.read_text(encoding='utf-8'))['services']


def _targets(service: dict[str, Any]) -> set[str]:
    out = set()
    for volume in service.get('volumes', []):
        out.add(
            volume['target'] if isinstance(volume, dict) else re.findall(r':(/[^:]+)', volume)[-1]
        )
    return out


def test_the_harness_front_mounts_the_restore_maintenance_folder_like_the_product() -> None:
    product = _targets(_services(ROOT / 'docker-compose.yml')['api'])
    harness = _targets(_services(HARNESS / 'compose.yml')['front'])
    assert '/run/op-maintenance' in product
    assert '/run/op-maintenance' in harness


def test_the_scale_proxy_accepts_bodies_as_large_as_the_edge_default() -> None:
    """The Cropwright edge's ``OP_CROPWRIGHT_INGEST_MAX_REQUEST_MB`` default (``frontend/docker-entrypoint.sh``)."""
    entry = (ROOT / 'frontend' / 'docker-entrypoint.sh').read_text(encoding='utf-8')
    edge_mb = int(_search(r'OP_CROPWRIGHT_INGEST_MAX_REQUEST_MB:-(\d+)', entry))
    proxy = (HARNESS / 'nginx' / 'proxy.inc').read_text(encoding='utf-8')
    assert _search(r'client_max_body_size (\d+)m;', proxy) == str(edge_mb)


def test_the_harness_api_names_the_deployments_primary_ingest_detector() -> None:
    """The catalog's default detector (``YOLO_MODEL``) is the deployment's primary ingest detector; the harness serves it."""
    rows = tomllib.loads((ROOT / 'src' / 'config' / 'env_catalog.toml').read_text(encoding='utf-8'))
    model = next(row['default'] for row in rows['setting'] if row['name'] == 'YOLO_MODEL')
    document = yaml.safe_load((HARNESS / 'compose.yml').read_text(encoding='utf-8'))
    shared = {k: v for k, v in document.items() if k.startswith('x-') and isinstance(v, dict)}
    envs = [v for v in shared.values() if 'OP_INGEST_SECONDARY_DETECTOR_MODEL' in v]
    assert envs, 'the shared api environment block'
    assert envs[0].get('OP_INGEST_PRIMARY_DETECTOR_MODEL') == model
