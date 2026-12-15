"""The seed writes the bound project's record, so it refuses any database that is not the live
harness's: the harness's PostgreSQL server names itself (``cluster_name``) in
``docker/test/compose.yml``, and no other stack sets that name."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

from scripts.curation.seed_live_harness import HARNESS_CLUSTER_NAME, require_harness_database


class _Session:
    def __init__(self, cluster_name: str) -> None:
        self.cluster_name = cluster_name
        self.statements: list[str] = []

    async def scalar(self, statement: Any) -> str:
        self.statements.append(str(statement))
        return self.cluster_name


@pytest.mark.asyncio
@pytest.mark.parametrize('cluster_name', ['', 'main', 'openprocessor', 'op-live-harness-2'])
async def test_a_database_that_is_not_the_harness_is_refused(cluster_name: str) -> None:
    session = _Session(cluster_name)
    with pytest.raises(SystemExit) as refused:
        await require_harness_database(session)
    assert refused.value.code == 2
    assert 'cluster_name' in session.statements[0]


@pytest.mark.asyncio
async def test_the_harness_database_is_accepted() -> (
    None
):  # smoke: the harness database is accepted
    await require_harness_database(_Session(HARNESS_CLUSTER_NAME))


def test_the_harness_compose_names_its_postgres_server_the_same() -> None:
    compose = Path('docker/test/compose.yml').read_text()
    assert f'"cluster_name={HARNESS_CLUSTER_NAME}"' in compose
