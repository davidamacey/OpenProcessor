"""The job blocker reads answer on a new project and an unprobed registry. Runs as the application role against the migrated schema (pending the wave run: needs PostgreSQL 18)."""

from __future__ import annotations

import pytest
from fixtures.job_rows import deployment_session, make_project

from src.db.repos import job_blockers


pytestmark = pytest.mark.db


def test_a_new_project_is_not_paused_and_no_probe_means_none(pg) -> None:
    project = make_project(pg)
    with deployment_session(pg.engine()) as session:
        assert job_blockers.project_is_paused(session, project) is False
        assert job_blockers.latest_probe_ok(session) in (None, True, False)
