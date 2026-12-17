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


def _healthcheck(path: Path, service: str) -> dict[str, Any]:
    check = yaml.safe_load(path.read_text())['services'][service]['healthcheck']
    assert isinstance(check, dict)
    return check


@pytest.mark.parametrize('service', ['postgres', 'backup-verify-db'])
def test_the_harness_database_healthcheck_is_the_products(service: str) -> None:
    product = _healthcheck(REPO / 'docker-compose.yml', service)
    harness = _healthcheck(REPO / 'docker' / 'test' / 'compose.yml', service)
    assert harness == product
