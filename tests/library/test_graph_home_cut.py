"""The record of the home the events were last cut with (``src/services/library/graph/home_cut.py``) and the events
job that writes it: a full build records the home it started with, an incremental one and a failed one do not, so
the places stage asks for a cut again until one has finished with the home it wrote (``knowledge_graph_plan.md`` 7.2)."""

from __future__ import annotations

import contextlib
import uuid
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any

import pytest

from src.domain.graph_model import HomeModel, Residence
from src.domain.graph_places import HOME, INFERRED, PlaceFact, StoredPlace
from src.services.library import events, settings
from src.services.library.graph import home_cut
from tests._fake_args import fake_session


if TYPE_CHECKING:
    import datetime as dt

PROJECT = uuid.UUID(int=41)
HOUSE = (10.0, 20.0)


class _Session:
    async def __aenter__(self) -> _Session:
        return self

    async def __aexit__(self, *_exc: object) -> None:
        return None


def _home(centre: tuple[float, float], start: dt.date | None = None) -> StoredPlace:
    fact = PlaceFact(HOME, centre, 100.0, None, None, 4, start, None, INFERRED)
    return StoredPlace(1, fact)


@pytest.mark.asyncio
async def test_the_stored_home_has_the_fingerprint_of_its_home_model(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async def frequent(*_a: Any) -> list[StoredPlace]:
        return [_home(HOUSE)]

    monkeypatch.setattr(home_cut.graph_entities, 'frequent_places', frequent)
    got = await home_cut.stored_fingerprint(fake_session(_Session()), PROJECT)
    assert got == HomeModel((Residence(HOUSE, None, None),), None, None).fingerprint()


@pytest.mark.asyncio
async def test_a_library_never_cut_has_been_cut_with_no_home(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async def values(*_a: Any) -> settings.LibraryValues:
        return settings.LibraryValues()

    monkeypatch.setattr(home_cut.library_settings, 'read_values', values)
    assert await home_cut.cut_fingerprint(fake_session(_Session()), PROJECT) == home_cut.NO_HOME


@pytest.mark.asyncio
async def test_the_record_is_a_machine_key_that_does_not_move_the_settings_revision(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    kept: list[tuple[Any, ...]] = []

    async def merge(_s: Any, project: uuid.UUID, keys: dict[str, str], *, by: str) -> None:
        kept.append((project, keys, by))

    monkeypatch.setattr(home_cut.settings_repo, 'merge_library_keys', merge)
    await home_cut.record_cut(fake_session(_Session()), PROJECT, 'abc')
    assert kept == [(PROJECT, {'home_model_cut': 'abc'}, home_cut.BY)]
    assert settings.values_of({'home_model_cut': 'abc'}).home_model_cut == 'abc'


@pytest.fixture
def job(monkeypatch: pytest.MonkeyPatch) -> SimpleNamespace:
    seen = SimpleNamespace(
        fingerprint='home-at-start', recorded=[], built=[], fail=False, policy='store'
    )

    @contextlib.asynccontextmanager
    async def bound(_ctx: Any):
        yield PROJECT

    async def policy(*_a: Any) -> events.event_places.CutState:
        return events.event_places.CutState(seen.policy, 1, stale=False, settled=False)

    async def analyser(*_a: Any) -> tuple[int, None]:
        return 5, None

    async def home(*_a: Any) -> None:
        return None

    async def fingerprint(*_a: Any) -> str:
        return seen.fingerprint

    async def record(_s: Any, _p: uuid.UUID, fp: str) -> None:
        seen.recorded.append(fp)

    async def build(*_a: Any, **_k: Any) -> dict[str, int]:
        seen.built.append(1)
        seen.fingerprint = 'home-changed-during-the-build'
        if seen.fail:
            msg = 'the build failed'
            raise RuntimeError(msg)
        return dict.fromkeys(('photos', 'events', 'trips', 'edges', 'pinned_kept'), 0)

    async def closed(*_a: Any) -> None:
        return None

    async def waiting(*_a: Any, **_k: Any) -> list[int]:
        return []

    monkeypatch.setattr(events, 'bound_job_project', bound)
    monkeypatch.setattr(events.event_places, 'cut_state', policy)
    monkeypatch.setattr(events, 'async_session_factory', lambda: _Session)
    monkeypatch.setattr(events, 'project_tx', lambda session, _p: session)
    monkeypatch.setattr(events, 'current_analyser', analyser)
    monkeypatch.setattr(events.home_cut, 'home_model', home)
    monkeypatch.setattr(events, 'build_window', build)
    monkeypatch.setattr(events, '_every_photo_closed', closed)
    monkeypatch.setattr(events, 'photos_waiting', waiting)
    monkeypatch.setattr(events.home_cut, 'stored_fingerprint', fingerprint)
    monkeypatch.setattr(events.home_cut, 'record_cut', record)
    return seen


def _ctx(scope: str) -> Any:
    return SimpleNamespace(params={'scope': scope}, cancelled=lambda: False)


@pytest.mark.asyncio
async def test_a_full_build_records_the_home_it_started_with(job: SimpleNamespace) -> None:
    await events.run_events_job(_ctx('full'))
    assert job.built == [1]
    assert job.recorded == ['home-at-start'], (
        'not the home that changed while it ran: that needs another cut'
    )


@pytest.mark.asyncio
async def test_a_failed_full_build_records_nothing(job: SimpleNamespace) -> None:
    job.fail = True
    with pytest.raises(RuntimeError):
        await events.run_events_job(_ctx('full'))
    assert job.recorded == []


@pytest.mark.asyncio
async def test_an_incremental_build_records_nothing(job: SimpleNamespace) -> None:
    await events.run_events_job(_ctx('incremental'))
    assert job.recorded == []
