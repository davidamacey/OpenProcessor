"""The active jobs that make a project busy. Runs as the application role against the migrated schema (pending the wave run: needs PostgreSQL 18)."""

from __future__ import annotations

import pytest
from fixtures.job_rows import deployment_session, make_project

from src.db.repos import project_busy
from src.domain import job_states


pytestmark = pytest.mark.db


def test_a_new_project_has_no_active_job(pg) -> None:
    project = make_project(pg)
    with deployment_session(pg.engine()) as session:
        assert project_busy.active_jobs(session, project, job_states.ACTIVE) == []
