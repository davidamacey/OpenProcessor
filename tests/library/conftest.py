"""Offline project records of each kind, bound the way a request binds its project."""

from __future__ import annotations

import sys
from dataclasses import replace
from pathlib import Path
from typing import TYPE_CHECKING, Any

import pytest
from _exclusion_worlds import make_world

from src.config.curation_accessors import base_curation_config
from src.config.project_context import bind_project
from src.config.projects import ProjectRecord, new_project_record


if TYPE_CHECKING:
    from collections.abc import Iterator

    from fixtures.job_fixtures import FakeProducer

# the database-tier seeds live in tests/db
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'db'))


@pytest.fixture(autouse=True)
def _no_real_broker(broker: FakeProducer) -> None:
    """A photo erase ends by starting ``library_render_sweep``; the recording fake takes that
    message so no test of this directory reaches a broker."""


@pytest.fixture
def world(pg: Any, bound_async_engine: Any) -> dict[str, Any]:
    """The eight-photo library of the exclusion tests (database tier)."""
    return make_world(pg)


@pytest.fixture
def library_record() -> ProjectRecord:
    return replace(new_project_record('memories', base_curation_config()), kind='library')


@pytest.fixture
def workspace_record() -> ProjectRecord:
    return new_project_record('cats', base_curation_config())


@pytest.fixture
def bound_library(library_record: ProjectRecord) -> Iterator[ProjectRecord]:
    with bind_project(library_record):
        yield library_record


@pytest.fixture
def job_registry(monkeypatch: pytest.MonkeyPatch, library_record: ProjectRecord) -> ProjectRecord:
    """The registry ``bound_job_project`` reads knows the library, so a handler that binds works and
    one that does not still meets ``ProjectNotBound`` from the project config it reads."""

    class Registry:
        async def ensure_fresh(self) -> None:
            return None

        def get(self, _slug: str) -> ProjectRecord:
            return library_record

    monkeypatch.setattr('src.services.jobs.bound.get_project_registry', Registry)
    return library_record


@pytest.fixture
def bound_workspace(workspace_record: ProjectRecord) -> Iterator[ProjectRecord]:
    with bind_project(workspace_record):
        yield workspace_record
