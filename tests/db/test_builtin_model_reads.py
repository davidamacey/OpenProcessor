"""The deployment-wide model row and engine row reads of the builtin seed. Runs as the application role against the migrated schema (pending the wave run: needs PostgreSQL 18)."""

from __future__ import annotations

import pytest
from fixtures.job_rows import deployment_session

from src.db.repos import models


pytestmark = pytest.mark.db


def test_an_unseeded_name_has_neither_a_model_nor_an_engine(pg) -> None:
    with deployment_session(pg.engine()) as session:
        assert models.find_deployment_model(session, 'sqc2c-none', 1) is None
        assert not models.has_engine_row(
            session,
            'sqc2c-none',
            trt_version='unrecorded',
            gpu_arch='unrecorded',
            build_profile='default',
        )
