"""The live harness's PostgreSQL servers wait exactly as long as an install's do.

RR3 (17 Dec): the harness gave PostgreSQL 2 minutes with no start period while the product gives it 3; on a busy
disk both test stacks were marked unhealthy during their first init and every stack tier went unrun. The harness
copies the product's healthcheck, so it never fails sooner than a real install would.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest
import yaml


REPO = Path(__file__).resolve().parents[2]


def _service(path: Path, service: str) -> dict[str, Any]:
    found = yaml.safe_load(path.read_text())['services'][service]
    assert isinstance(found, dict)
    return found


def _healthcheck(path: Path, service: str) -> dict[str, Any]:
    check = _service(path, service)['healthcheck']
    assert isinstance(check, dict)
    return check


@pytest.mark.parametrize('service', ['postgres', 'backup-verify-db'])
def test_the_harness_database_healthcheck_is_the_products(service: str) -> None:
    product = _healthcheck(REPO / 'docker-compose.yml', service)
    harness = _healthcheck(REPO / 'docker' / 'test' / 'compose.yml', service)
    assert harness == product


def test_the_harness_database_is_given_the_products_time_to_stop() -> None:
    """rr20 (23 Dec): stopped with 10 s, the server was killed in its shutdown checkpoint and then spent 87 s on
    crash recovery, far past the job lease the restart test measures."""
    product = _service(REPO / 'docker-compose.yml', 'postgres')
    harness = _service(REPO / 'docker' / 'test' / 'compose.yml', 'postgres')
    assert product['stop_grace_period'] == '60s'
    assert harness.get('stop_grace_period') == product['stop_grace_period']
