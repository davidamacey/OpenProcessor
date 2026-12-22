"""Turning a model off against activating a profile that runs it, on two connections.

The two writes take one advisory lock (``MODEL_CHOICE``), so the second waits for the first's commit and then reads
what it stored: never both a model that is off and a profile in force that runs it.
"""

from __future__ import annotations

import asyncio
import uuid
from typing import TYPE_CHECKING, Any

import pytest
from _config_fixtures import make_project
from curation._ingest_profile_world import body as ingest_body
from fixtures.job_rows import sql

from src.config.settings import PREVIOUS_DETECTOR_MODEL as MODEL
from src.core.exceptions import RequestRejectedError
from src.db.session import async_session_factory, project_tx
from src.services.accounts.audit import AuditContext
from src.services.config_store import documents, project_usage
from src.services.models import model_switch
from src.services.server_settings import service


if TYPE_CHECKING:
    from collections.abc import Awaitable, Callable

pytestmark = [pytest.mark.db, pytest.mark.usefixtures('bound_async_engine')]

NAME = 'parts'


@pytest.fixture
def project(pg: Any) -> tuple[uuid.UUID, str]:
    """A project with a stored ingest profile that runs the model, not active; no server settings row."""
    slug = f'race-{uuid.uuid4().hex[:8]}'
    project = make_project(pg, slug)
    sql(pg, "DELETE FROM deployment_settings WHERE key = 'server_settings'")

    async def save() -> None:
        async with async_session_factory()() as session, project_tx(session, project):
            await documents.repo.save_config(
                session,
                project_id=project,
                kind='ingest_profile',
                name=NAME,
                body=ingest_body(model=MODEL),
                expected_revision=None,
            )

    asyncio.run(save())
    return project, slug


def _hold(real: Callable[..., Awaitable[Any]]) -> tuple[Any, asyncio.Event, asyncio.Event]:
    """``real``, then a stop inside the caller's transaction until ``go``."""
    wrote, go = asyncio.Event(), asyncio.Event()

    async def held(*args: Any, **kwargs: Any) -> Any:
        answer = await real(*args, **kwargs)
        wrote.set()
        await go.wait()
        return answer

    return held, wrote, go


async def _turn_off() -> None:
    await service.save(
        {'models': {'turned_off': [MODEL]}}, expected_revision=0, context=AuditContext()
    )


async def _activate(project: uuid.UUID) -> None:
    await documents.activate(
        axis='ingest_profile', name=NAME, revision=1, expected_active=None, project_id=project
    )


async def _second_waits_for_the_first(
    first: Awaitable[None], second: Awaitable[None], wrote: asyncio.Event, go: asyncio.Event
) -> BaseException | None:
    """What the second write raised, once the first (held after its write) has committed."""
    running = asyncio.ensure_future(first)
    await asyncio.wait_for(wrote.wait(), 20)
    waiting = asyncio.ensure_future(second)
    done, _ = await asyncio.wait({waiting}, timeout=1.0)
    go.set()
    await asyncio.wait_for(running, 20)
    (outcome,) = await asyncio.wait_for(asyncio.gather(waiting, return_exceptions=True), 20)
    assert not done, 'the second write did not wait for the first'
    return outcome


def _stored(pg: Any) -> list[str]:
    rows = sql(
        pg,
        "SELECT value -> 'models' -> 'turned_off' FROM deployment_settings WHERE key = 'server_settings'",
    )
    return rows[0][0] if rows else []


def test_a_profile_is_not_activated_over_a_model_that_is_being_turned_off(
    pg: Any, project: tuple[uuid.UUID, str], monkeypatch: pytest.MonkeyPatch
) -> None:
    async def race() -> tuple[BaseException | None, dict[str, frozenset[str]]]:
        held, wrote, go = _hold(service.repo.write)
        monkeypatch.setattr(service.repo, 'write', held)
        refused = await _second_waits_for_the_first(_turn_off(), _activate(project[0]), wrote, go)
        return refused, await project_usage.ingest_models_by_project()

    refused, in_force = asyncio.run(race())

    assert isinstance(refused, RequestRejectedError)
    assert isinstance(refused.detail, dict)
    assert (refused.detail['error'], refused.detail['model']) == ('model_disabled', MODEL)
    assert _stored(pg) == [MODEL]
    assert in_force[project[1]] == frozenset()


def test_a_model_is_not_turned_off_under_a_profile_that_is_being_activated(
    pg: Any, project: tuple[uuid.UUID, str], monkeypatch: pytest.MonkeyPatch
) -> None:
    async def race() -> tuple[BaseException | None, dict[str, frozenset[str]]]:
        held, wrote, go = _hold(documents.repo.activate)
        monkeypatch.setattr(documents.repo, 'activate', held)
        refused = await _second_waits_for_the_first(_activate(project[0]), _turn_off(), wrote, go)
        return refused, await project_usage.ingest_models_by_project()

    refused, in_force = asyncio.run(race())

    assert isinstance(refused, model_switch.ModelKeptOnError)
    assert refused.model == MODEL
    assert _stored(pg) == []
    assert in_force[project[1]] == frozenset({MODEL})
