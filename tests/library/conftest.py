"""Offline project records of each kind, bound the way a request binds its project.

The tests marked ``host_data`` need data only the round host holds (video set V) and run only when ``-m host_data``
asks (``tests/_tiers.py``).
"""

from __future__ import annotations

from dataclasses import replace
from typing import TYPE_CHECKING, Any

import pytest
from _exclusion_worlds import make_world
from _tiers import deselect_unless_asked

from src.config.curation_accessors import base_curation_config
from src.config.project_context import bind_project
from src.config.projects import ProjectRecord, new_project_record
from src.db.repos import library_video_reads
from src.services.library import first_reports, tiles
from src.services.privacy import cover_redaction, redact_boxes


if TYPE_CHECKING:
    from collections.abc import Iterator

    from fixtures.job_fixtures import FakeProducer

# the database-tier seeds live in tests/db


@pytest.fixture(autouse=True)
def _no_real_broker(broker: FakeProducer) -> None:
    """A photo erase ends by starting ``library_render_sweep``; the recording fake takes that
    message so no test of this directory reaches a broker."""


@pytest.fixture(autouse=True)
def _no_storyboards(monkeypatch: pytest.MonkeyPatch) -> None:
    """A moment is framed from the storyboards of its videos; the offline tests hold none unless one
    replaces this read."""

    async def none(*_a: Any, **_k: Any) -> dict[int, Any]:
        return {}

    monkeypatch.setattr(library_video_reads, 'storyboards_by_photo_keys', none)


@pytest.fixture(autouse=True)
def _no_privacy_row_in_offline_tiles(
    request: pytest.FixtureRequest, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A tile page reads the privacy row first; an offline test over a faked session shows every subject
    (the database tier reads the real row, and ``test_tiles_redact`` and ``test_video_detail`` replace this read)."""
    if request.node.get_closest_marker('db') is not None:
        return

    async def show(*_a: Any) -> dict[str, str]:
        return {}

    monkeypatch.setattr(tiles, 'surface_styles', show)
    monkeypatch.setattr(redact_boxes, 'surface_styles', show)
    monkeypatch.setattr(cover_redaction, 'surface_styles', show)


@pytest.fixture(autouse=True)
def _library_holds_no_photo_for_first_reports(monkeypatch: pytest.MonkeyPatch) -> None:
    """The first statistics and health jobs read the database to see what a library lacks; the offline tests
    of a run end or an assignment tick ask for none unless one replaces this read."""

    async def none(*_a: Any, **_k: Any) -> list[str]:
        return []

    monkeypatch.setattr(first_reports, 'read_wanted', none)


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
    one that does not still meets ``ProjectNotBoundError`` from the project config it reads."""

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


def pytest_collection_modifyitems(config: pytest.Config, items: list[pytest.Item]) -> None:
    deselect_unless_asked(config, items, 'host_data')
