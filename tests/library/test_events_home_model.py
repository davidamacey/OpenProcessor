"""The home the events job cuts with (``graph.home_cut.home_model``) and the graph build the job starts after a run that
changed events (``knowledge_graph_plan.md`` sections 7.2 and 7.4). The database reads are replaced; the rules are
the code's own."""

from __future__ import annotations

import contextlib
import datetime as dt
import uuid
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any

import pytest

from src.domain.graph_model import Residence
from src.domain.graph_places import FREQUENT, HOME, INFERRED, SETTING, PlaceFact, StoredPlace
from src.domain.library_events import Interpolation
from src.services.library import events, settings
from src.services.library.graph import home_cut
from tests._fake_args import fake_session


if TYPE_CHECKING:
    from collections.abc import Sequence

PROJECT = uuid.UUID(int=77)
HOUSE = (10.0, 20.0)
FLAT = (14.0, 24.0)


class _Session:
    async def __aenter__(self) -> _Session:
        return self

    async def __aexit__(self, *_exc: object) -> None:
        return None


def _fact(
    kind: str = HOME,
    centre: tuple[float, float] = HOUSE,
    start: dt.date | None = None,
    end: dt.date | None = None,
    within: str | None = None,
    source: str = INFERRED,
) -> PlaceFact:
    return PlaceFact(kind, centre, 100.0, None, None, 5, start, end, source, within=within)


@pytest.fixture
def world(monkeypatch: pytest.MonkeyPatch) -> SimpleNamespace:
    seen = SimpleNamespace(
        values=settings.LibraryValues(), places=[], towns={}, started=[], town_reads=0
    )

    async def read_values(*_a: Any) -> settings.LibraryValues:
        return seen.values

    async def frequent(*_a: Any) -> list[StoredPlace]:
        return [StoredPlace(i + 1, f) for i, f in enumerate(seen.places)]

    async def town_country(_s: Any, geonames_id: int) -> str | None:
        seen.town_reads += 1
        return seen.towns.get(geonames_id)

    monkeypatch.setattr(home_cut.library_settings, 'read_values', read_values)
    monkeypatch.setattr(home_cut.graph_entities, 'frequent_places', frequent)
    monkeypatch.setattr(home_cut.events_repo, 'town_country', town_country)
    return seen


async def _model(policy: str = 'store'):
    return await home_cut.home_model(fake_session(_Session()), PROJECT, policy)


@pytest.mark.asyncio
async def test_the_home_model_holds_the_stored_residences_and_the_library_zone(
    world: SimpleNamespace,
) -> None:
    world.values = settings.LibraryValues(time_zone='Europe/Lisbon')
    world.places = [
        _fact(HOME, HOUSE, None, dt.date(2020, 5, 1)),
        _fact(HOME, FLAT, dt.date(2020, 5, 2), None),
        _fact(FREQUENT, (1.0, 2.0)),
    ]
    model = await _model()
    assert model is not None
    assert model.residences == (
        Residence(HOUSE, None, dt.date(2020, 5, 1)),
        Residence(FLAT, dt.date(2020, 5, 2), None),
    )
    assert model.time_zone == 'Europe/Lisbon'


@pytest.mark.asyncio
async def test_the_policy_drop_has_no_home_model(world: SimpleNamespace) -> None:
    world.places = [_fact()]
    assert await _model('drop') is None


@pytest.mark.asyncio
async def test_a_library_with_no_residence_has_a_model_with_none(world: SimpleNamespace) -> None:
    model = await _model()
    assert model is not None
    assert model.residences == ()
    assert model.country_code is None


@pytest.mark.asyncio
async def test_a_town_as_home_place_gets_its_country_from_the_data_set(
    world: SimpleNamespace,
) -> None:
    world.values = settings.LibraryValues(home_place='locality:2267057')
    world.towns = {2267057: 'PT'}
    model = await _model()
    assert model is not None
    assert model.country_code == 'PT'


@pytest.mark.asyncio
async def test_a_region_or_country_as_home_place_names_its_country_itself(
    world: SimpleNamespace,
) -> None:
    world.values = settings.LibraryValues(home_place='admin1:DE.BY')
    model = await _model()
    assert model is not None
    assert model.country_code == 'DE'
    assert world.town_reads == 0


@pytest.mark.asyncio
async def test_the_home_country_of_an_inferred_residence_is_that_of_the_place_it_is_in(
    world: SimpleNamespace,
) -> None:
    world.towns = {42: 'NL'}
    world.places = [
        _fact(HOME, HOUSE, None, dt.date(2020, 1, 1), within='country:PT'),
        _fact(HOME, FLAT, dt.date(2020, 1, 2), None, within='locality:42', source=INFERRED),
    ]
    model = await _model()
    assert model is not None
    assert model.country_code == 'NL', 'the residence that started last'


@pytest.mark.asyncio
async def test_a_setting_residence_with_no_place_has_no_country(world: SimpleNamespace) -> None:
    world.places = [_fact(HOME, HOUSE, source=SETTING, within=None)]
    model = await _model()
    assert model is not None
    assert model.country_code is None


# --- the graph build after a run that changed events --------------------------------------------------------------


@pytest.fixture
def job(monkeypatch: pytest.MonkeyPatch) -> SimpleNamespace:
    seen = SimpleNamespace(edges=3, cancelled=False, starts=[])

    @contextlib.asynccontextmanager
    async def bound(_ctx: Any):
        yield PROJECT

    async def policy(*_a: Any) -> events.event_places.CutState:
        return events.event_places.CutState('store', 1, stale=False, settled=False)

    async def analyser(*_a: Any) -> tuple[int, Interpolation]:
        return 5, Interpolation(36, 100.0)

    async def home(*_a: Any) -> None:
        return None

    async def fingerprint(*_a: Any) -> str:
        return 'fp'

    async def record(*_a: Any) -> None:
        return None

    async def build(*_a: Any, **_k: Any) -> dict[str, int]:
        return {
            'photos': 9,
            'events': 1,
            'trips': 0,
            'edges': seen.edges,
            'pinned_kept': 0,
        }

    async def closed(*_a: Any) -> None:
        return None

    async def waiting(*_a: Any, **_k: Any) -> list[int]:
        return []

    async def start(project: uuid.UUID, kind: str, key: str, **kw: Any) -> bool:
        seen.starts.append((project, kind, key, kw))
        return True

    monkeypatch.setattr(events, 'bound_job_project', bound)
    monkeypatch.setattr(events.event_places, 'cut_state', policy)
    monkeypatch.setattr(events, 'async_session_factory', lambda: _Session)
    monkeypatch.setattr(events, 'project_tx', lambda session, _p: session)
    monkeypatch.setattr(events, 'current_analyser', analyser)
    monkeypatch.setattr(events.home_cut, 'home_model', home)
    monkeypatch.setattr(events, 'build_window', build)
    monkeypatch.setattr(events, '_every_photo_closed', closed)
    monkeypatch.setattr(events, 'photos_waiting', waiting)
    monkeypatch.setattr(events, 'start_job_or_busy', start)
    monkeypatch.setattr(events.home_cut, 'stored_fingerprint', fingerprint)
    monkeypatch.setattr(events.home_cut, 'record_cut', record)
    return seen


def _ctx(scope: str, seen: SimpleNamespace) -> Any:
    return SimpleNamespace(
        params={'scope': scope},
        cancelled=lambda: seen.cancelled,
        job_id=uuid.UUID(int=5),
        progress=None,
    )


@pytest.mark.asyncio
async def test_a_full_run_that_changed_edges_starts_the_graph_build(job: SimpleNamespace) -> None:
    await events.run_events_job(_ctx('full', job))
    [(project, kind, key, kw)] = job.starts
    assert (project, kind) == (PROJECT, 'library_graph_build')
    assert key == f'library_graph_build:events:{uuid.UUID(int=5)}'
    assert kw['params'] == {'scope': 'full'}
    assert kw['parent_job_id'] == uuid.UUID(int=5)


@pytest.mark.asyncio
async def test_a_run_that_changed_no_edge_starts_nothing(job: SimpleNamespace) -> None:
    job.edges = 0
    await events.run_events_job(_ctx('full', job))
    assert job.starts == []


@pytest.mark.asyncio
async def test_a_cancelled_run_starts_nothing(job: SimpleNamespace) -> None:
    job.cancelled = True
    await events.run_events_job(_ctx('full', job))
    assert job.starts == []


@pytest.mark.asyncio
async def test_an_incremental_run_with_changed_edges_starts_the_graph_build(
    job: SimpleNamespace, monkeypatch: pytest.MonkeyPatch
) -> None:
    batches: list[Sequence[int]] = [[1, 2], []]

    async def waiting(*_a: Any, **_k: Any) -> Sequence[int]:
        return batches.pop(0)

    async def span(*_a: Any) -> tuple[dt.datetime, dt.datetime]:
        now = dt.datetime(2026, 6, 1, 12, 0, tzinfo=dt.UTC).replace(tzinfo=None)
        return now, now

    async def progress(*_a: Any) -> None:
        return None

    monkeypatch.setattr(events, 'photos_waiting', waiting)
    monkeypatch.setattr(events.repo, 'span_of', span)
    ctx = _ctx('incremental', job)
    ctx.progress = progress
    await events.run_events_job(ctx)
    assert [k for _p, k, _key, _kw in job.starts] == ['library_graph_build']


@pytest.mark.asyncio
async def test_an_incremental_run_that_regroups_nothing_starts_no_graph_build(
    job: SimpleNamespace, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Nothing new to regroup changes no photo of an event, so the graph has nothing to read again; the nightly
    graph build covers a change of its own rules."""
    job.edges = 0
    batches: list[Sequence[int]] = [[1, 2], []]

    async def waiting(*_a: Any, **_k: Any) -> Sequence[int]:
        return batches.pop(0)

    async def span(*_a: Any) -> tuple[dt.datetime, dt.datetime]:
        moment = dt.datetime(2026, 6, 1, 12, 0, tzinfo=dt.UTC).replace(tzinfo=None)
        return moment, moment

    async def progress(*_a: Any) -> None:
        return None

    monkeypatch.setattr(events, 'photos_waiting', waiting)
    monkeypatch.setattr(events.repo, 'span_of', span)
    ctx = _ctx('incremental', job)
    ctx.progress = progress
    await events.run_events_job(ctx)
    assert job.starts == []
