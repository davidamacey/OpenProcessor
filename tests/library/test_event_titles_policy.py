"""Events, memories and calendar matches name no more of a place than the location policy allows: a stored label is
held back at once, the events are cut again after the purge, and the stored memory titles lose their place. The
database reads are replaced; the rules are the code's own. The twin against a database is
``test_event_titles_policy_db.py``."""

from __future__ import annotations

import asyncio
import contextlib
import datetime as dt
import uuid
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any, cast

import pytest

from src.db.repos import (
    calendar_matches as match_repo,
    library_event_reads as event_reads,
    library_events as events_repo,
    library_memory_reads as memory_reads,
    library_memory_writes as memory_writes,
    library_places as places_repo,
    settings as settings_repo,
)
from src.domain.calendar_matching import PEOPLE_LABEL, PLACE_LABEL, TIME_LABEL
from src.domain.graph_trips import TripPlace
from src.domain.library_events import Interpolation
from src.domain.memory_titles import load_templates
from src.domain.place_names import PlaceNames
from src.schemas.curation.library_calendar import CalendarMatchesQuery
from src.schemas.curation.library_create import EventsQuery
from src.schemas.curation.memories_profile import MemoriesProfileBody
from src.services.library import event_lists, events, settings
from src.services.library.calendar import matching
from src.services.library.memories import candidates, kinds_more, retitle, served_about
from src.services.library.memories.candidate_types import BuildContext
from src.services.library.memories.eligibility import Eligibility
from src.services.periodic import library_events
from tests._fake_args import fake_session


if TYPE_CHECKING:
    from src.tasks.runtime.context import JobContext


PROJECT = uuid.UUID(int=41)
EVENT_ID = uuid.UUID(int=42)
START = dt.datetime.fromisoformat('2026-06-13T10:00:00')
END = dt.datetime.fromisoformat('2026-06-13T18:00:00')
TOWN = 'Sintra, Portugal'


class _Session:
    async def __aenter__(self) -> _Session:
        return self

    async def __aexit__(self, *_exc: object) -> None:
        return None


@contextlib.asynccontextmanager
async def _tx(session: Any, _project: Any) -> Any:
    yield session


class World:
    """The project's settings row and places, shared by every fake."""

    def __init__(self, monkeypatch: pytest.MonkeyPatch) -> None:
        self.policy = 'store'
        self.library: dict[str, Any] = {}
        self.revision = 4
        self.open_places = False
        self.dataset: str | None = 'towns-1'
        self.started: list[tuple[str, str, dict[str, Any]]] = []
        monkeypatch.setattr(settings_repo, 'get_settings', self._get_settings)
        monkeypatch.setattr(settings_repo, 'merge_library_keys', self._merge)
        monkeypatch.setattr(places_repo, 'pending_photos', self._pending)
        monkeypatch.setattr(places_repo, 'dataset_version', self._dataset)

    async def _get_settings(self, *_a: Any, **_k: Any) -> Any:
        return SimpleNamespace(
            location_policy=self.policy, library=dict(self.library), revision=self.revision
        )

    async def _merge(self, _s: Any, _p: Any, keys: Any, *, by: str) -> None:
        self.library.update(keys)

    async def _pending(self, *_a: Any, **_k: Any) -> list[int]:
        return [1] if self.open_places else []

    async def _dataset(self, *_a: Any) -> str | None:
        return self.dataset

    def tightened(self, policy: str, *, purged: bool = True, cut: bool = False) -> None:
        self.policy = policy
        self.library = {}
        if purged:
            self.library['location_purged_policy'] = policy
        if cut:
            self.library['events_cut_policy'] = policy


@pytest.fixture
def world(monkeypatch: pytest.MonkeyPatch) -> World:
    return World(monkeypatch)


# --- the served label --------------------------------------------------------------------------------------------


@pytest.fixture
def served(world: World, monkeypatch: pytest.MonkeyPatch) -> World:
    """One stored event labelled with a town, as the list, the page and a search hit read it."""
    row = event_reads.EventRow(5, EVENT_ID, 'event', START, END, TOWN)

    async def rows(*_a: Any, **_k: Any) -> dict[int, event_reads.EventRow]:
        return {5: row}

    async def page(*_a: Any, **_k: Any) -> list[event_reads.EventRow]:
        return [row]

    async def one(*_a: Any) -> event_reads.EventRow:
        return row

    async def summaries(*_a: Any) -> dict[int, event_reads.MemberSummary]:
        return {5: event_reads.MemberSummary(5, 12, None)}

    async def total(*_a: Any, **_k: Any) -> tuple[int, bool]:
        return 1, False

    async def nothing(*_a: Any, **_k: Any) -> dict[int, Any]:
        return {}

    async def empty(*_a: Any, **_k: Any) -> list[Any]:
        return []

    async def notes(*_a: Any) -> dict[int, Any]:
        return {5: SimpleNamespace(note=None, revision=0)}

    async def scope(*_a: Any) -> None:
        return None

    async def values(*_a: Any) -> settings.LibraryValues:
        return settings.LibraryValues()

    async def no_suggestion(*_a: Any) -> None:
        return None

    monkeypatch.setattr(event_lists, 'project_tx', _tx)
    monkeypatch.setattr(event_lists.timeline, 'scope_for', scope)
    monkeypatch.setattr(
        event_lists.query, 'build', lambda *_a: SimpleNamespace(where=(), params={})
    )
    monkeypatch.setattr(event_lists.settings, 'read_values', values)
    monkeypatch.setattr(event_lists.match_reads, 'event_rows', rows)
    monkeypatch.setattr(event_lists.match_reads, 'refs_of', nothing)
    monkeypatch.setattr(event_lists.reads, 'event_page', page)
    monkeypatch.setattr(event_lists.reads, 'event_row', one)
    monkeypatch.setattr(event_lists.reads, 'event_total', total)
    monkeypatch.setattr(event_lists.reads, 'member_summaries', summaries)
    monkeypatch.setattr(event_lists.reads, 'day_counts', empty)
    monkeypatch.setattr(event_lists.photo_reads, 'pin_pictures', nothing)
    monkeypatch.setattr(event_lists, 'covers_by_key', nothing)
    monkeypatch.setattr(event_lists.words, 'notes_of', notes)
    monkeypatch.setattr(event_lists, '_note_suggestion', no_suggestion)
    monkeypatch.setattr(event_lists.meaning_answers, 'of_event', empty)
    return world


async def _cards(surface: str) -> Any:
    session = fake_session(_Session())
    if surface == 'list':
        return (await event_lists.list_events(session, PROJECT, EventsQuery(notable=False))).events[
            0
        ]
    if surface == 'page':
        return await event_lists.get_event(session, PROJECT, str(EVENT_ID))
    return (await event_lists.cards_of(session, PROJECT, [5]))[5]  # search hits, calendar matches


@pytest.mark.parametrize('surface', ['list', 'page', 'hit'])
@pytest.mark.parametrize(
    ('policy', 'cut', 'label'),
    [
        ('store', False, TOWN),
        ('drop', False, None),
        ('drop', True, None),
        ('store_coarse', False, None),
        (
            'store_coarse',
            True,
            TOWN,
        ),  # the cut under this policy wrote the label, so it is served as stored
    ],
)
def test_a_stored_label_is_served_only_as_the_policy_allows(
    served: World, surface: str, policy: str, cut: bool, label: str | None
) -> None:
    served.tightened(policy, cut=cut)
    card = asyncio.run(_cards(surface))
    assert card.place_label == label
    assert card.title == ('Saturday, June 13, 2026' if label is None else f'Saturday in {label}')


# --- the events tick and the cut ---------------------------------------------------------------------------------


@pytest.fixture
def tick(world: World, monkeypatch: pytest.MonkeyPatch) -> World:
    record = SimpleNamespace(kind='library')
    project = SimpleNamespace(id=PROJECT, slug='lib', lock_key=1, record=record)

    async def each(_lock: int, body: Any, *, task: str) -> None:
        await body(project)

    async def start(_project: Any, kind: str, key: str, **kw: Any) -> bool:
        world.started.append((kind, key, kw['params']))
        return True

    async def analyser(*_a: Any) -> tuple[int, Interpolation]:
        return 5, Interpolation(36, 100.0)

    async def waiting(*_a: Any) -> list[int]:
        return []

    monkeypatch.setattr(library_events, 'for_each_project', each)
    monkeypatch.setattr(library_events, 'async_session_factory', lambda: _Session)
    monkeypatch.setattr(library_events, 'project_tx', _tx)
    monkeypatch.setattr(library_events, 'start_job_or_busy', start)
    monkeypatch.setattr(events, 'current_analyser', analyser)
    monkeypatch.setattr(events, 'photos_waiting', waiting)
    return world


def _tick(world: World) -> list[dict[str, Any]]:
    world.started.clear()
    asyncio.run(library_events.tick(now=7_200.0))
    return [params for kind, _key, params in world.started if kind == 'library_events_build']


@pytest.mark.parametrize('policy', ['drop', 'store_coarse'])
def test_the_tick_starts_one_full_build_once_the_purge_is_recorded(
    tick: World, policy: str
) -> None:
    tick.tightened(policy)
    assert _tick(tick) == [{'scope': 'full'}]
    tick.library['events_cut_policy'] = policy  # the build recorded its cut
    assert _tick(tick) == []


def test_the_tick_waits_for_the_purge_and_for_the_open_places(tick: World) -> None:
    tick.tightened('store_coarse', purged=False)
    assert _tick(tick) == []
    tick.tightened('store_coarse')
    tick.open_places = True
    assert _tick(tick) == []
    tick.dataset = None  # with no towns data set the rows stay open for ever
    assert _tick(tick) == [{'scope': 'full'}]


def test_a_purge_under_store_starts_no_build(tick: World) -> None:
    tick.tightened('store')
    assert _tick(tick) == []


@pytest.fixture
def job(world: World, monkeypatch: pytest.MonkeyPatch) -> SimpleNamespace:
    seen = SimpleNamespace(policies=[], retitled=0, matches=0, during=None)

    @contextlib.asynccontextmanager
    async def bound(_ctx: Any) -> Any:
        yield PROJECT

    async def analyser(*_a: Any) -> tuple[int, Interpolation]:
        return 5, Interpolation(36, 100.0)

    async def build(*_a: Any, policy: str, **_k: Any) -> dict[str, int]:
        seen.policies.append(policy)
        if seen.during is not None:
            seen.during()
        return {'photos': 0, 'events': 0, 'trips': 0, 'edges': 0, 'pinned_kept': 0}

    async def nothing(*_a: Any) -> None:
        return None

    async def fingerprint(*_a: Any) -> str:
        return 'fp'

    async def forget(_project: uuid.UUID) -> int:
        seen.retitled += 1
        return 1

    async def forget_matches(_project: uuid.UUID) -> int:
        seen.matches += 1
        return 1

    monkeypatch.setattr(events, 'bound_job_project', bound)
    monkeypatch.setattr(events, 'async_session_factory', lambda: _Session)
    monkeypatch.setattr(events, 'project_tx', _tx)
    monkeypatch.setattr(events, 'current_analyser', analyser)
    monkeypatch.setattr(events.home_cut, 'home_model', nothing)
    monkeypatch.setattr(events, 'build_window', build)
    monkeypatch.setattr(events, '_every_photo_closed', nothing)
    monkeypatch.setattr(events.home_cut, 'stored_fingerprint', fingerprint)
    monkeypatch.setattr(events.home_cut, 'record_cut', nothing)
    monkeypatch.setattr(retitle, 'forget_places', forget)
    monkeypatch.setattr(matching, 'forget_places', forget_matches)
    return seen


def _run_full() -> None:
    ctx = SimpleNamespace(
        params={'scope': 'full'}, cancelled=lambda: False, job_id=uuid.UUID(int=9)
    )
    asyncio.run(events.run_events_job(cast('JobContext', ctx)))


@pytest.mark.parametrize('policy', ['drop', 'store_coarse'])
def test_a_full_build_retitles_the_memories_and_records_its_cut(
    world: World, job: SimpleNamespace, policy: str
) -> None:
    world.tightened(policy)
    _run_full()
    assert (job.policies, job.retitled, job.matches) == ([policy], 1, 1)
    assert world.library['events_cut_policy'] == policy
    _run_full()  # a later full build under the same policy leaves the titles alone
    assert job.retitled == 1


def test_a_build_before_the_purge_records_no_cut(world: World, job: SimpleNamespace) -> None:
    world.tightened('store_coarse', purged=False)
    _run_full()
    assert 'events_cut_policy' not in world.library


def test_a_policy_saved_during_the_build_records_no_cut(world: World, job: SimpleNamespace) -> None:
    world.tightened('store_coarse')

    def change() -> None:
        world.policy, world.revision = 'drop', world.revision + 1

    job.during = change
    _run_full()
    assert 'events_cut_policy' not in world.library


def test_a_coarse_cut_names_the_region_and_never_the_town(monkeypatch: pytest.MonkeyPatch) -> None:
    async def counts(*_a: Any) -> list[events_repo.PlaceCount]:
        return [
            events_repo.PlaceCount(0, 'PT', '14', 'Sintra', 3),
            events_repo.PlaceCount(0, 'PT', '14', 'Cascais', 2),
            events_repo.PlaceCount(0, 'PT', '11', 'Porto', 4),
        ]

    async def regions(*_a: Any) -> dict[tuple[str, str], str]:
        return {('PT', '14'): 'Lisbon District', ('PT', '11'): 'Porto District'}

    monkeypatch.setattr(events.repo, 'place_counts', counts)
    monkeypatch.setattr(events.library_place_reads, 'admin1_names', regions)
    session = fake_session(SimpleNamespace())
    named = asyncio.run(events.place_labels(session, [[1, 2]], towns=True))
    coarse = asyncio.run(events.place_labels(session, [[1, 2]], towns=False))
    assert named == ['Porto, Portugal']
    assert coarse == ['Lisbon District, Portugal']


# --- memories ----------------------------------------------------------------------------------------------------


def _ctx(names: PlaceNames) -> BuildContext:
    return BuildContext(
        PROJECT,
        MemoriesProfileBody(),
        dt.date(2026, 7, 1),
        Eligibility(('s.x',), {}),
        names=names,
    )


def _trip_facts(monkeypatch: pytest.MonkeyPatch, names: PlaceNames) -> dict[str, Any]:
    trip = memory_reads.EventRow(1, 'trip', START, END, 40, TOWN, True, None)
    day = memory_reads.EventRow(2, 'event', START, END, 40, TOWN, True, 1)

    async def rows(_s: Any, _p: Any, kind: str) -> list[memory_reads.EventRow]:
        return [trip] if kind == 'trip' else [day]

    async def counts(_s: Any, _p: Any, keys: Any, *_a: Any) -> dict[int, int]:
        return dict.fromkeys(keys, 40)

    async def places(*_a: Any) -> dict[int, list[TripPlace]]:
        return {1: [TripPlace('locality:1', 'Sintra', 'admin1:PT.14', 3)]}

    monkeypatch.setattr(candidates.event_standout, 'event_rows', rows)
    monkeypatch.setattr(candidates.reads, 'eligible_counts', counts)
    monkeypatch.setattr(candidates.graph_reads, 'trip_places', places)
    (found,) = asyncio.run(candidates.trips(fake_session(SimpleNamespace()), _ctx(names)))
    return dict(found.facts)


def test_a_trip_memory_takes_no_town_the_policy_does_not_keep(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    assert _trip_facts(monkeypatch, PlaceNames(True, True, True))['place'] == 'Sintra, Portugal'
    assert 'place' not in _trip_facts(monkeypatch, PlaceNames(True, False, True))
    assert 'place' not in _trip_facts(monkeypatch, PlaceNames())


@pytest.mark.parametrize(('allowed', 'place'), [(True, 'Lisbon'), (False, None)])
def test_a_calendar_memory_takes_the_stored_label_only_when_it_may_be_named(
    monkeypatch: pytest.MonkeyPatch, allowed: bool, place: str | None
) -> None:
    match = kinds_more.occasions.AcceptedMatch(
        uuid.uuid4(), 5, 90, 'Wedding', 'default', START, END, 'Lisbon', False
    )

    async def matches(*_a: Any) -> list[Any]:
        return [match]

    async def counts(*_a: Any) -> dict[int, int]:
        return {90: 40}

    monkeypatch.setattr(kinds_more.occasions, 'accepted_matches', matches)
    monkeypatch.setattr(kinds_more.reads, 'eligible_counts', counts)
    ctx = _ctx(PlaceNames(allowed, allowed, allowed))
    (found,) = asyncio.run(kinds_more.calendar_entries(fake_session(SimpleNamespace()), ctx))
    assert found.facts.get('place') == place


@pytest.mark.parametrize(
    ('policy', 'cut', 'place_chip', 'event_label'),
    [
        ('store', False, 'locality:2267057', 'Saturday in Lisbon'),
        ('store_coarse', True, None, 'Saturday in Lisbon'),
        ('store_coarse', False, None, 'Saturday, June 13, 2026'),
        ('drop', True, None, 'Saturday, June 13, 2026'),
    ],
)
def test_a_memorys_subjects_name_no_more_than_the_policy(
    world: World,
    monkeypatch: pytest.MonkeyPatch,
    policy: str,
    cut: bool,
    place_chip: str | None,
    event_label: str,
) -> None:
    async def about(*_a: Any) -> list[Any]:
        return [
            SimpleNamespace(subject_key=3, weight=1.0),
            SimpleNamespace(subject_key=5, weight=0.5),
        ]

    async def labels(*_a: Any) -> list[Any]:
        label = served_about.graph_fact_reads.EntityLabel
        return [
            label(3, uuid.UUID(int=3), 'event', None, None),
            label(5, uuid.UUID(int=5), 'place', 'Lisbon', 'locality:2267057'),
        ]

    async def rows(*_a: Any) -> dict[int, Any]:
        return {3: event_reads.EventRow(3, uuid.UUID(int=3), 'event', START, END, 'Lisbon')}

    async def members(*_a: Any) -> list[Any]:
        return []

    monkeypatch.setattr(served_about.graph_trigger_reads, 'about_of_memories', about)
    monkeypatch.setattr(served_about.graph_fact_reads, 'entity_labels', labels)
    monkeypatch.setattr(served_about.graph_fact_reads, 'group_members', members)
    monkeypatch.setattr(served_about.match_reads, 'event_rows', rows)
    world.tightened(policy, cut=cut)
    facts = asyncio.run(
        served_about.about_facts(
            fake_session(SimpleNamespace()), PROJECT, 9, 'en', load_templates('en')
        )
    )
    assert [f.label for f in facts if f.kind == 'event'] == [event_label]
    assert [f.place for f in facts if f.kind == 'place'] == ([place_chip] if place_chip else [])


@pytest.mark.parametrize(
    ('source', 'title', 'expected'),
    [
        ('template', 'Trip to Sintra, Portugal, June 2026', 'Trip, June 2026'),
        ('template', 'Dinner in Sintra, Portugal', 'Around the table'),
        ('template', 'Ana and Bo on the trail', None),
        ('vlm', 'Golden days in Sintra', 'Trip, June 2026'),
    ],
)
def test_stored_machine_titles_and_their_chapters_lose_the_place(
    monkeypatch: pytest.MonkeyPatch, source: str, title: str, expected: str | None
) -> None:
    kind = 'trip' if title.startswith(('Trip', 'Golden')) else 'event'
    stored = memory_writes.MachineTitle(9, kind, source, dt.date(2026, 6, 13), title)
    renamed: list[tuple[int, str]] = []
    chapters: list[tuple[int, str, str]] = []
    folded: list[int] = []

    async def page(_s: Any, _p: Any, after: int, _limit: int) -> list[Any]:
        return [stored] if after < 9 else []

    async def rename(_s: Any, names: dict[int, str]) -> None:
        renamed.extend(names.items())

    async def retitle_chapters(_s: Any, titles: dict[int, tuple[str, str]]) -> None:
        chapters.extend((key, old, new) for key, (old, new) in titles.items())

    async def lock(_s: Any, keys: Any) -> list[int]:
        return list(keys)

    async def fold(_s: Any, _p: Any, keys: Any) -> None:
        folded.extend(keys)

    async def values(*_a: Any) -> settings.LibraryValues:
        return settings.LibraryValues()

    monkeypatch.setattr(retitle, 'async_session_factory', lambda: _Session)
    monkeypatch.setattr(retitle, 'project_tx', _tx)
    monkeypatch.setattr(retitle.library_settings, 'read_values', values)

    async def forget_drafts(*_a: Any) -> None:
        return None

    monkeypatch.setattr(retitle.drafts, 'forget_drafts', forget_drafts)
    monkeypatch.setattr(retitle.writes, 'machine_titles', page)
    monkeypatch.setattr(retitle.writes, 'rename_machines', rename)
    monkeypatch.setattr(retitle.writes, 'retitle_chapters', retitle_chapters)
    monkeypatch.setattr(retitle, 'lock_entities', lock)
    monkeypatch.setattr(retitle, 'store_entity_states', fold)
    changed = asyncio.run(retitle.forget_places(PROJECT))
    if expected is None:
        assert (changed, renamed, chapters, folded) == (0, [], [], [])
    else:
        assert (changed, renamed, folded) == (1, [(9, expected)], [9])
        assert chapters == [(9, title, expected)]


# --- calendar matches --------------------------------------------------------------------------------------------


@pytest.mark.parametrize(
    ('cut', 'place', 'labels'),
    [
        (True, 'Sintra', 2),  # a town stored under store is not in the label of the coarse cut
        (True, 'Portugal', 3),
        (False, 'Portugal', 2),
    ],
)
def test_a_match_serves_its_place_reason_only_when_the_place_may_be_named(
    world: World, monkeypatch: pytest.MonkeyPatch, cut: bool, place: str, labels: int
) -> None:
    world.tightened('store_coarse', cut=cut)
    found = SimpleNamespace(
        match_id=uuid.UUID(int=8),
        calendar_event_key=1,
        event_entity_key=5,
        score=0.9,
        decided_by=None,
        reasons=[
            {'label': TIME_LABEL, 'value': '100%'},
            {'label': PLACE_LABEL, 'value': place},
            {'label': PEOPLE_LABEL, 'value': '1 of 1 named in the title are in the photos'},
        ],
    )

    async def matches(*_a: Any) -> list[Any]:
        return [found]

    async def entries(*_a: Any) -> dict[int, Any]:
        return {1: None}

    async def cards(*_a: Any) -> dict[int, Any]:
        return {5: SimpleNamespace(place_label='Lisbon District, Portugal' if cut else None)}

    async def total(*_a: Any) -> int:
        return 1

    monkeypatch.setattr(matching, 'project_tx', _tx)
    monkeypatch.setattr(match_repo, 'matches_page', matches)
    monkeypatch.setattr(match_repo, 'matches_total', total)
    monkeypatch.setattr(matching.calendar_repo, 'entries_by_keys', entries)
    monkeypatch.setattr(matching.event_lists, 'cards_of', cards)
    monkeypatch.setattr(matching, 'entry_row', lambda _e: None)
    monkeypatch.setattr(matching, 'CalendarMatch', SimpleNamespace)
    monkeypatch.setattr(matching, 'CalendarMatches', SimpleNamespace)
    page = asyncio.run(
        matching.list_matches(
            fake_session(SimpleNamespace()), PROJECT, CalendarMatchesQuery(state='suggested')
        )
    )
    assert len(page.matches[0].reasons) == labels
