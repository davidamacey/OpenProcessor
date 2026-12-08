"""Found live (32 API workers): after activating a region profile, ingest on
the other workers kept seeding no region work for the whole run -- those
workers only refreshed their config snapshot when a config route landed on
them, and no ingest route does."""

from __future__ import annotations

import time
from dataclasses import replace
from datetime import UTC, datetime
from types import SimpleNamespace
from typing import TYPE_CHECKING, cast

import pytest

from src.config.curation_accessors import base_curation_config
from src.config.project_context import bind_project
from src.config.projects import ProjectRecord, resources_for_new
from src.routers.curation import _project_deps
from src.services.config_store.documents import activate, save_config
from src.services.config_store.store import get_config_store, reset_config_stores


if TYPE_CHECKING:
    from collections.abc import Iterator

    from fastapi import Request


@pytest.fixture(autouse=True)
def _reset() -> Iterator[None]:
    reset_config_stores()
    yield
    reset_config_stores()


@pytest.mark.asyncio
async def test_a_project_route_sees_an_activation_made_through_another_worker(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    now = datetime.now(UTC).isoformat()
    record = ProjectRecord(
        slug='alpha',
        display_name='alpha',
        description='',
        status='active',
        revision=1,
        created_at=now,
        updated_at=now,
        origin=None,
        resources=resources_for_new('alpha', base_curation_config()),
    )

    async def _bind(_slug: str, **_scope: object) -> ProjectRecord:
        return record

    monkeypatch.setattr(_project_deps, '_resolve_and_bind', _bind)

    with bind_project(record):
        store = get_config_store()
        await store.refresh()  # this worker's snapshot, taken before the activation
        doc, _ = await save_config(
            kind='region_profile', name='wheel', body={}, expected_revision=None
        )
        await activate(
            axis='detection_profile',
            name='wheel',
            revision=doc.revision,
            expected_active=None,
        )
        # ...and has been idle for a while, as an unlucky worker's would be.
        store.current = replace(store.current, loaded_at=time.monotonic() - 30)
        assert store.current.active_profile is None

        await _project_deps.bind_path_project(
            cast('Request', SimpleNamespace(method='GET')), 'alpha'
        )

        assert store.current.active_profile == ('wheel', doc.revision)
