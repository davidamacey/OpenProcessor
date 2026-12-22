"""Reads a route makes on the request's own session run inside the project's transaction, on a real PostgreSQL.

``read_values`` keeps the library settings in the process, so a route that read them with no scope worked until the
entry aged out and then answered 500 (``scope_not_set``): these run with a cold cache."""

from __future__ import annotations

import asyncio
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any

import pytest

from src.db.session import async_session_factory
from src.routers.curation import phone
from src.schemas.curation.admin_settings import PhoneSettings as PhoneSection
from src.services.curation import review_empty_reason
from src.services.library import settings


if TYPE_CHECKING:
    from collections.abc import Awaitable, Callable

    from sqlalchemy.ext.asyncio import AsyncSession

pytestmark = [pytest.mark.db, pytest.mark.usefixtures('bound_async_engine')]


async def _on_a_request_session(read: Callable[[AsyncSession], Awaitable[Any]]) -> Any:
    async with async_session_factory()() as session:
        return await read(session)


@pytest.fixture
def library(pg: Any) -> Any:
    from tests.phone import test_sync_marks

    settings._VALUES_CACHE.clear()
    return test_sync_marks._library(pg)


def test_the_phone_config_answers_with_a_cold_settings_cache(
    library: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(phone, 'current_project_id', lambda: library)
    server: Any = SimpleNamespace(phones=PhoneSection())
    config = asyncio.run(_on_a_request_session(lambda s: phone.get_phone_config(s, server)))
    assert config.hint_kinds


def test_an_empty_review_queue_with_a_score_floor_says_why(library: Any) -> None:
    filters = SimpleNamespace(min_mistakenness=0.5)
    reason = asyncio.run(
        _on_a_request_session(
            lambda s: review_empty_reason.compute_empty_reason('to_label', filters, s, library)
        )
    )
    assert reason == 'item scores never computed'
