"""What was stored before the location policy was tightened is served no finer than the policy: a memory's card, its
chapters and its slideshow, a phone's title draft, a decided calendar match and the facts a phone is told; and the
gates of the builders that name a place. The database reads are replaced; the rules are the code's own."""

from __future__ import annotations

import asyncio
import contextlib
import datetime as dt
import uuid
from types import SimpleNamespace
from typing import Any

import pytest

from src.core.exceptions import RequestRejectedError
from src.db.repos import (
    calendar_matches as match_repo,
    library_events as events_repo,
    library_memory_reads as memory_reads,
    library_memory_title_facts as title_reads,
    library_memory_views as views,
    memory_timeline_reads as timeline_reads,
    music_tracks,
    phone_hints as drafts_repo,
    settings as settings_repo,
)
from src.db.repos.entity_words import CollectionRow
from src.domain.library_events import Segmentation
from src.domain.place_names import PlaceNames
from src.schemas.curation.library_create import MemoriesQuery
from src.schemas.curation.library_organise import PhotoTile
from src.schemas.curation.memories_profile import MemoriesProfileBody
from src.schemas.curation.wire_base import sample
from src.services.library import events, search_collections, settings, timelines
from src.services.library.calendar import matching
from src.services.library.event_graph_facts import GraphFacts
from src.services.library.memories import builder, candidates, detail, facts, retitle
from src.services.library.memories.candidate_types import BuildContext
from src.services.library.memories.eligibility import Eligibility
from src.services.phone import title_facts, titles
from tests._fake_args import fake_session


PROJECT = uuid.UUID(int=61)
MEMORY = uuid.UUID(int=62)
START = dt.datetime.fromisoformat('2026-06-13T10:00:00')
END = dt.datetime.fromisoformat('2026-06-13T18:00:00')
DAY = dt.date(2026, 6, 13)
PLACED = 'Trip to Sintra, Portugal, June 2026'
UNPLACED = 'Trip, June 2026'
TYPED = 'Our week in Sintra'


class Policy:
    """The settings row every gate reads."""

    def __init__(self, monkeypatch: pytest.MonkeyPatch) -> None:
        self.policy = 'store'
        self.cut: str | None = None

        async def row(*_a: Any, **_k: Any) -> Any:
            library = {} if self.cut is None else {'events_cut_policy': self.cut}
            return SimpleNamespace(location_policy=self.policy, library=library, revision=1)

        monkeypatch.setattr(settings_repo, 'get_settings', row)

    def set(self, policy: str, *, cut: bool = False) -> None:
        self.policy, self.cut = policy, policy if cut else None


@pytest.fixture
def policy(monkeypatch: pytest.MonkeyPatch) -> Policy:
    return Policy(monkeypatch)


def _tx(*_a: Any) -> Any:
    return contextlib.nullcontext()


def _memory(name: str = PLACED, machine: str = PLACED) -> views.MemoryRow:
    return views.MemoryRow(
        entity_key=9,
        entity_id=MEMORY,
        kind='trip',
        name=name,
        machine_name=machine,
        subtitle=None,
        description=None,
        period_start=DAY,
        period_end=DAY,
        mood=None,
        title_source='template',
        reasons={},
        state='suggested',
        seen_at=None,
        cover_photo_key=101,
        revision=1,
        stage='ready',
        n_new_photos=0,
        score_terms=None,
    )


SERVED = [
    ('store', False, PLACED, PLACED, PLACED),
    ('drop', False, PLACED, PLACED, UNPLACED),
    ('store_coarse', False, PLACED, PLACED, UNPLACED),
    # the cut under this policy retitled the stored memories, so a title is served as stored
    (
        'store_coarse',
        True,
        'Trip to Portugal, June 2026',
        'Trip to Portugal, June 2026',
        'Trip to Portugal, June 2026',
    ),
    ('drop', False, TYPED, PLACED, TYPED),  # a title a person typed stays
]


# --- the memory's card and chapters ------------------------------------------------------------------------------


@pytest.fixture
def library(monkeypatch: pytest.MonkeyPatch) -> SimpleNamespace:
    """One memory of two photos in one chapter titled as the memory."""
    seen = SimpleNamespace(row=_memory(), chapter=PLACED)
    tile = PhotoTile.model_validate(sample(PhotoTile))

    async def eligibility(*_a: Any) -> Eligibility:
        return Eligibility((), {})

    async def row(*_a: Any) -> views.MemoryRow:
        return seen.row

    async def page(*_a: Any, **_k: Any) -> list[views.MemoryRow]:
        return [seen.row]

    async def chapters(*_a: Any) -> list[views.ChapterRow]:
        return [views.ChapterRow(0, seen.chapter, None)]

    async def members(*_a: Any) -> list[views.MemberRow]:
        return [views.MemberRow(101, 0, 'member', None, [])]

    async def keyed(*_a: Any) -> list[Any]:
        return [(101, tile)]

    async def counts(*_a: Any) -> dict[int, int]:
        return {9: 1}

    async def covers(*_a: Any) -> dict[int, int]:
        return {9: 101}

    async def pin(*_a: Any) -> dict[int, Any]:
        return {101: SimpleNamespace(image_id='a' * 32, cache_key='b' * 12)}

    async def redactions(*_a: Any) -> dict[int, Any]:
        return {101: SimpleNamespace()}

    async def nothing(*_a: Any, **_k: Any) -> Any:
        return {}

    async def empty(*_a: Any, **_k: Any) -> list[Any]:
        return []

    async def zero(*_a: Any, **_k: Any) -> int:
        return 0

    async def total(*_a: Any, **_k: Any) -> tuple[int, bool]:
        return 1, False

    async def notes(*_a: Any) -> dict[int, Any]:
        return {9: SimpleNamespace(note=None)}

    async def values(*_a: Any) -> settings.LibraryValues:
        return settings.LibraryValues()

    async def scope(*_a: Any) -> None:
        return None

    monkeypatch.setattr(detail, 'eligibility', eligibility)
    monkeypatch.setattr(detail, 'project_tx', _tx)
    monkeypatch.setattr(detail, 'project_api_base', lambda: '/api')
    monkeypatch.setattr(detail, 'picture_thumbnail_url', lambda *_a: '/api/cover')
    monkeypatch.setattr(detail, 'served', lambda _r: {})
    monkeypatch.setattr(detail.views, 'memory_row', row)
    monkeypatch.setattr(detail.views, 'list_page', page)
    monkeypatch.setattr(detail.views, 'chapters', chapters)
    monkeypatch.setattr(detail.views, 'member_page', members)
    monkeypatch.setattr(detail.views, 'eligible_covers', covers)
    monkeypatch.setattr(detail.views, 'total', total)
    monkeypatch.setattr(detail.views, 'kind_counts', nothing)
    monkeypatch.setattr(detail.views, 'added_count', zero)
    monkeypatch.setattr(detail.eligible_reads, 'eligible_counts', counts)
    monkeypatch.setattr(detail.photo_reads, 'pin_pictures', pin)
    monkeypatch.setattr(detail, 'covers_by_key', redactions)
    monkeypatch.setattr(detail.writes, 'mark_seen', nothing)
    monkeypatch.setattr(detail.memory_surfaced, 'picks_of_days', empty)
    monkeypatch.setattr(detail.query, 'library_scope', scope)
    monkeypatch.setattr(detail, 'keyed_tiles_for', keyed)
    monkeypatch.setattr(detail.list_moments, 'highlights', nothing)
    monkeypatch.setattr(detail.list_moments, 'video_keys_of', lambda _t: [])
    monkeypatch.setattr(detail.words, 'notes_of', notes)
    monkeypatch.setattr(detail, 'period_facts', empty)
    monkeypatch.setattr(detail.drafts, 'draft_of', _no_draft)
    monkeypatch.setattr(detail, 'about_facts', empty)
    monkeypatch.setattr(detail.meaning_answers, 'of_photos', empty)
    monkeypatch.setattr(detail.library_settings, 'read_values', values)
    monkeypatch.setattr(detail.library_settings, 'day_of', lambda _v: DAY)
    return seen


async def _no_draft(*_a: Any) -> None:
    return None


@pytest.mark.parametrize(('policy_name', 'cut', 'name', 'machine', 'shown'), SERVED)
def test_a_memory_card_serves_its_stored_title_only_as_the_policy_allows(
    policy: Policy,
    library: SimpleNamespace,
    policy_name: str,
    cut: bool,
    name: str,
    machine: str,
    shown: str,
) -> None:
    policy.set(policy_name, cut=cut)
    library.row = _memory(name, machine)
    page = asyncio.run(detail.list_memories(fake_session(), PROJECT, MemoriesQuery(limit=10)))
    assert [m.title for m in page.memories] == [shown]


@pytest.mark.parametrize(('policy_name', 'cut', 'name', 'machine', 'shown'), SERVED)
def test_a_memorys_chapters_serve_their_titles_only_as_the_policy_allows(
    policy: Policy,
    library: SimpleNamespace,
    policy_name: str,
    cut: bool,
    name: str,
    machine: str,
    shown: str,
) -> None:
    policy.set(policy_name, cut=cut)
    library.row, library.chapter = _memory(name, machine), machine
    memory = asyncio.run(detail.get_memory(fake_session(), PROJECT, str(MEMORY)))
    assert memory.title == shown
    # a chapter is made from the generator's title, so a typed title is not copied to it
    assert [c.title for c in memory.chapters] == [UNPLACED if name == TYPED else shown]


# --- the slideshow -----------------------------------------------------------------------------------------------


@pytest.mark.parametrize(('policy_name', 'cut', 'name', 'machine', 'shown'), SERVED)
def test_a_built_slideshow_takes_its_titles_only_as_the_policy_allows(
    policy: Policy,
    monkeypatch: pytest.MonkeyPatch,
    policy_name: str,
    cut: bool,
    name: str,
    machine: str,
    shown: str,
) -> None:
    policy.set(policy_name, cut=cut)

    async def memory(*_a: Any) -> timeline_reads.MemoryRow:
        return timeline_reads.MemoryRow(9, name, None, None, 'trip', 'template', DAY, machine)

    async def member_rows(*_a: Any) -> list[timeline_reads.MemberRow]:
        return [timeline_reads.MemberRow(101, uuid.UUID(int=501), 0, machine, None)]

    async def eligible(_s: Any, _p: Any, _e: Any, keys: Any, _m: Any = None) -> set[int]:
        return set(keys)

    async def video_spans(*_a: Any) -> tuple[frozenset[int], dict[int, Any]]:
        return frozenset(), {}

    async def nothing(*_a: Any) -> Any:
        return {}

    async def no_track(*_a: Any) -> list[Any]:
        return []

    async def rules(*_a: Any) -> str:
        return 'rules'

    async def values(*_a: Any) -> settings.LibraryValues:
        return settings.LibraryValues()

    monkeypatch.setattr(timelines, '_memory', memory)
    monkeypatch.setattr(timeline_reads, 'member_rows', member_rows)
    monkeypatch.setattr(timeline_reads, 'stored_timeline', _no_draft)
    monkeypatch.setattr(timelines, 'eligible_photo_keys', eligible)
    monkeypatch.setattr(timelines.clips, 'video_spans', video_spans)
    monkeypatch.setattr(timelines, '_subjects', nothing)
    monkeypatch.setattr(timelines, 'eligibility', rules)
    monkeypatch.setattr(timelines, 'project_tx', _tx)
    monkeypatch.setattr(timelines, 'project_api_base', lambda: '/api')
    monkeypatch.setattr(timelines.photo_reads, 'pictures_by_image_id', nothing)
    monkeypatch.setattr(music_tracks, 'list_all', no_track)
    monkeypatch.setattr(settings, 'read_values', values)
    served = asyncio.run(timelines.get_timeline(fake_session(), PROJECT, str(MEMORY)))
    assert served.timeline.title_card is not None
    assert served.timeline.title_card.title == shown
    assert served.timeline.items[0].chapter_title == (UNPLACED if name == TYPED else shown)


# --- the search hit of a memory ----------------------------------------------------------------------------------


@pytest.mark.parametrize(
    ('policy_name', 'cut', 'name', 'words', 'snippet', 'found'),
    [
        ('store', False, PLACED, 'sintra', None, [PLACED]),
        ('drop', False, PLACED, 'sintra', None, []),
        ('store_coarse', False, PLACED, 'sintra trip', None, []),
        # the words are in the title as it is served
        ('drop', False, PLACED, 'june trip', None, [UNPLACED]),
        # the person's own note or description matched
        ('drop', False, PLACED, 'sintra', 'lunch in Sintra', [UNPLACED]),
        ('drop', False, TYPED, 'sintra', None, [TYPED]),
        # every typed word is tested, past the number a title picker uses
        ('drop', False, PLACED, 'trip ' * 8 + 'sintra', None, []),
        (
            'store_coarse',
            True,
            'Trip to Portugal, June 2026',
            'portugal',
            None,
            ['Trip to Portugal, June 2026'],
        ),
    ],
)
def test_a_collection_search_names_and_finds_a_memory_only_as_the_policy_allows(
    policy: Policy,
    library: SimpleNamespace,
    monkeypatch: pytest.MonkeyPatch,
    policy_name: str,
    cut: bool,
    name: str,
    words: str,
    snippet: str | None,
    found: list[str],
) -> None:
    policy.set(policy_name, cut=cut)
    library.row = _memory(name, PLACED if name == TYPED else name)

    async def by_keys(*_a: Any) -> list[views.MemoryRow]:
        return [library.row]

    async def pin(*_a: Any) -> dict[int, Any]:
        return {101: SimpleNamespace(image_id='a' * 32, cache_key='b' * 12)}

    async def redactions(*_a: Any) -> dict[int, Any]:
        return {101: SimpleNamespace()}

    async def counts(*_a: Any) -> dict[int, int]:
        return {9: 1}

    async def covers(*_a: Any) -> dict[int, int]:
        return {9: 101}

    async def eligibility(*_a: Any) -> Eligibility:
        return Eligibility((), {})

    monkeypatch.setattr(search_collections, 'eligibility', eligibility)
    monkeypatch.setattr(search_collections, 'project_tx', _tx)
    monkeypatch.setattr(search_collections, 'project_api_base', lambda: '/api')
    monkeypatch.setattr(search_collections, 'picture_thumbnail_url', lambda *_a: '/api/cover')
    monkeypatch.setattr(search_collections, 'pin_pictures', pin)
    monkeypatch.setattr(search_collections, 'covers_by_key', redactions)
    monkeypatch.setattr(search_collections.memory_views, 'rows_by_keys', by_keys)
    monkeypatch.setattr(search_collections.memory_views, 'eligible_covers', covers)
    monkeypatch.setattr(search_collections.eligible_reads, 'eligible_counts', counts)
    got = asyncio.run(
        search_collections._memory_shown(
            fake_session(), PROJECT, [CollectionRow(9, MEMORY, 'memory', name, snippet)], words
        )
    )
    assert [s.title for s in got.values()] == found


@pytest.mark.parametrize(
    ('policy_name', 'cut', 'generated_searched'),
    [('store', False, True), ('drop', False, False), ('drop', True, True)],
)
def test_a_title_search_leaves_out_generated_titles_until_they_hold_no_old_place(
    policy: Policy,
    library: SimpleNamespace,
    monkeypatch: pytest.MonkeyPatch,
    policy_name: str,
    cut: bool,
    generated_searched: bool,
) -> None:
    asked: list[Any] = []

    async def page(*_a: Any, **kwargs: Any) -> list[views.MemoryRow]:
        asked.append(kwargs.get('typed_titles_only'))
        return []

    async def total(*_a: Any, **kwargs: Any) -> tuple[int, bool]:
        asked.append(kwargs.get('typed_titles_only'))
        return 0, False

    policy.set(policy_name, cut=cut)
    monkeypatch.setattr(detail.views, 'list_page', page)
    monkeypatch.setattr(detail.views, 'total', total)
    asyncio.run(detail.list_memories(fake_session(), PROJECT, MemoriesQuery(q='sintra')))
    assert asked == [not generated_searched] * 2


# --- the phone's title draft -------------------------------------------------------------------------------------


DRAFT = drafts_repo.Draft(9, 'A day in Sintra', 1, 'offered', None, dt.datetime.now(dt.UTC))


@pytest.fixture
def draft(monkeypatch: pytest.MonkeyPatch) -> list[str]:
    """One offered draft that names a town; the list collects the titles applied."""
    applied: list[str] = []

    async def found(*_a: Any) -> drafts_repo.Draft:
        return DRAFT

    async def names(*_a: Any) -> dict[int, str]:
        return {}

    async def served_row(*_a: Any) -> views.MemoryRow:
        return _memory()

    async def patch(_p: Any, _m: Any, body: Any) -> None:
        applied.append(body.title)

    async def mark(*_a: Any) -> str:
        return 'memory'

    monkeypatch.setattr(drafts_repo, 'draft_of', found)
    monkeypatch.setattr(drafts_repo, 'device_names', names)
    monkeypatch.setattr(titles, 'served_row', served_row)
    monkeypatch.setattr(titles, 'project_tx', _tx)
    monkeypatch.setattr(titles, 'async_session_factory', lambda: contextlib.nullcontext)
    monkeypatch.setattr(titles.edits, 'patch_memory', patch)
    monkeypatch.setattr(titles, '_mark', mark)
    return applied


@pytest.mark.parametrize(
    ('policy_name', 'cut', 'offered'),
    [
        ('store', False, True),
        ('drop', False, False),
        ('store_coarse', False, False),
        ('store_coarse', True, True),
    ],
)
def test_a_draft_made_before_the_policy_was_tightened_is_not_served_or_applied(
    policy: Policy, draft: list[str], policy_name: str, cut: bool, offered: bool
) -> None:
    policy.set(policy_name, cut=cut)
    view = asyncio.run(detail.draft_view(fake_session(), PROJECT, 9, 1))
    assert (None if view is None else view.text) == (DRAFT.draft if offered else None)
    if offered:
        asyncio.run(titles.use(PROJECT, str(MEMORY)))
        assert draft == [DRAFT.draft]
    else:
        with pytest.raises(RequestRejectedError):
            asyncio.run(titles.use(PROJECT, str(MEMORY)))
        assert draft == []


def test_the_retitle_removes_every_stored_draft(monkeypatch: pytest.MonkeyPatch) -> None:
    removed: list[uuid.UUID] = []

    async def forget(_session: Any, project: uuid.UUID) -> None:
        removed.append(project)

    async def none(*_a: Any) -> list[Any]:
        return []

    async def values(*_a: Any) -> settings.LibraryValues:
        return settings.LibraryValues()

    monkeypatch.setattr(retitle, 'async_session_factory', lambda: contextlib.nullcontext)
    monkeypatch.setattr(retitle, 'project_tx', _tx)
    monkeypatch.setattr(retitle.library_settings, 'read_values', values)
    monkeypatch.setattr(retitle.writes, 'machine_titles', none)
    monkeypatch.setattr(retitle.drafts, 'forget_drafts', forget)
    asyncio.run(retitle.forget_places(PROJECT))
    assert removed == [PROJECT]


# --- the calendar matches ----------------------------------------------------------------------------------------


def test_the_recut_takes_the_places_the_events_no_longer_name_out_of_every_match(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    time = {'label': 'Photos inside the entry', 'value': '100%'}

    def place(value: str) -> dict[str, str]:
        return {'label': 'Place agrees', 'value': value}

    pages = [
        [
            match_repo.PlaceReasons(
                uuid.UUID(int=1), [time, place('Sintra')], 'Lisbon District, Portugal'
            ),
            match_repo.PlaceReasons(
                uuid.UUID(int=2), [time, place('Portugal')], 'Lisbon District, Portugal'
            ),
        ],
        [match_repo.PlaceReasons(uuid.UUID(int=3), [place('Sintra')], None)],
    ]
    asked: list[uuid.UUID | None] = []
    stored: dict[uuid.UUID, list[dict[str, str]]] = {}

    async def read(_s: Any, _p: Any, after: uuid.UUID | None, _limit: int) -> list[Any]:
        asked.append(after)
        return pages[len(asked) - 1]

    async def write(_s: Any, _p: Any, reasons: dict[uuid.UUID, Any]) -> None:
        stored.update(reasons)

    monkeypatch.setattr(matching, 'CHUNK', 2)
    monkeypatch.setattr(matching, 'async_session_factory', lambda: contextlib.nullcontext)
    monkeypatch.setattr(matching, 'project_tx', _tx)
    monkeypatch.setattr(match_repo, 'place_reasons', read)
    monkeypatch.setattr(match_repo, 'set_reasons', write)
    assert asyncio.run(matching.forget_places(PROJECT)) == 2
    assert asked == [None, uuid.UUID(int=2)]
    assert stored == {uuid.UUID(int=1): [time], uuid.UUID(int=3): []}


# --- the facts a phone is told -----------------------------------------------------------------------------------


@pytest.mark.parametrize(
    ('policy_name', 'places'),
    [('store', ['Sintra']), ('store_coarse', ['Portugal']), ('drop', [])],
)
def test_a_phone_is_told_no_finer_a_place_than_the_policy(
    monkeypatch: pytest.MonkeyPatch, policy_name: str, places: list[str]
) -> None:
    async def stored_places(*_a: Any) -> list[title_reads.PlaceOfMemory]:
        return [title_reads.PlaceOfMemory(9, 'Sintra', None, 'PT', 3)]  # not yet purged

    async def none(*_a: Any) -> list[Any]:
        return []

    async def meanings(*_a: Any) -> dict[int, Any]:
        return {}

    async def language(*_a: Any) -> str:
        return 'en'

    monkeypatch.setattr(title_facts.reads, 'places_of', stored_places)
    monkeypatch.setattr(title_facts.reads, 'people_of', none)
    monkeypatch.setattr(title_facts.meaning_reads, 'meanings_of_events', meanings)
    monkeypatch.setattr(title_facts, '_language', language)
    memory = drafts_repo.WantingMemory(9, MEMORY, 'trip', DAY, DAY, 1, None)
    found = asyncio.run(
        title_facts.read(fake_session(), PROJECT, [memory], Eligibility((), {}), policy_name)
    )
    assert found[9].places == places


# --- the gates of the builders -----------------------------------------------------------------------------------


def _ctx(names: PlaceNames) -> BuildContext:
    return BuildContext(
        PROJECT, MemoriesProfileBody(), dt.date(2026, 7, 1), Eligibility(('s.x',), {}), names=names
    )


def _event_candidate(monkeypatch: pytest.MonkeyPatch, names: PlaceNames) -> Any:
    row = memory_reads.EventRow(2, 'event', START, END, 40, 'Sintra, Portugal', True, None)

    async def counts(*_a: Any) -> dict[int, int]:
        return {2: 40}

    monkeypatch.setattr(candidates.reads, 'eligible_counts', counts)
    (found,) = asyncio.run(
        candidates._from_entities(
            fake_session(),
            _ctx(names),
            'event',
            [[row]],
            1,
            graph={2: GraphFacts(first_place=1.0, first_name='Sintra')},
        )
    )
    return found


def test_an_event_memory_takes_its_stored_label_only_when_it_may_be_named(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    named = _event_candidate(monkeypatch, PlaceNames(True, True, True))
    assert named.facts['place'] == 'Sintra, Portugal'
    assert 'place' not in _event_candidate(monkeypatch, PlaceNames(True, False, False)).facts


def test_a_first_visit_is_named_only_where_a_town_may_be(monkeypatch: pytest.MonkeyPatch) -> None:
    named = _event_candidate(monkeypatch, PlaceNames(True, True, True))
    assert named.graph.first_name == 'Sintra'
    held = _event_candidate(monkeypatch, PlaceNames(True, False, True))
    assert held.graph.first_name is None


@pytest.mark.parametrize(
    ('policy_name', 'cut', 'names'),
    [
        ('store', False, PlaceNames(True, True, True, True)),
        ('store_coarse', False, PlaceNames(True, False, False, False)),
        ('drop', False, PlaceNames()),
    ],
)
def test_a_build_names_places_as_the_stored_policy_allows(
    policy: Policy,
    monkeypatch: pytest.MonkeyPatch,
    policy_name: str,
    cut: bool,
    names: PlaceNames,
) -> None:
    policy.set(policy_name, cut=cut)

    async def profile(*_a: Any) -> MemoriesProfileBody:
        return MemoriesProfileBody()

    async def weights(_s: Any, _p: Any, stored: Any) -> Any:
        return stored.weights

    async def values(*_a: Any) -> settings.LibraryValues:
        return settings.LibraryValues()

    monkeypatch.setattr(builder, 'load_profile', profile)
    monkeypatch.setattr(builder, 'effective_weights', weights)
    monkeypatch.setattr(builder.library_settings, 'read_values', values)
    ctx, _values = asyncio.run(
        builder._context(fake_session(), PROJECT, START.replace(tzinfo=dt.UTC), Eligibility((), {}))
    )
    assert ctx.names == names


@pytest.mark.parametrize(('policy_name', 'listed'), [('store', True), ('store_coarse', False)])
def test_the_facts_of_a_period_list_towns_only_where_they_may_be_named(
    policy: Policy, monkeypatch: pytest.MonkeyPatch, policy_name: str, listed: bool
) -> None:
    policy.set(policy_name)

    async def towns(*_a: Any) -> list[Any]:
        return [SimpleNamespace(name='Sintra', key='locality:1', n=3)]

    async def none(*_a: Any) -> list[Any]:
        return []

    async def trips(*_a: Any) -> Any:
        return SimpleNamespace(count=0, title=None)

    async def values(*_a: Any) -> settings.LibraryValues:
        return settings.LibraryValues()

    monkeypatch.setattr(facts.reads, 'top_places', towns)
    monkeypatch.setattr(facts.reads, 'days_of_range', none)
    monkeypatch.setattr(facts.reads, 'top_people', none)
    monkeypatch.setattr(facts.reads, 'trips_in_range', trips)
    monkeypatch.setattr(facts.library_settings, 'read_values', values)
    found = asyncio.run(
        facts.period_facts(fake_session(), PROJECT, 'period', DAY, DAY, Eligibility((), {}))
    )
    assert [f.value for f in found] == (['Sintra'] if listed else [])


@pytest.mark.parametrize(('policy_name', 'cleared'), [('store', []), ('store_coarse', [[7]])])
def test_a_kept_event_with_no_group_loses_its_old_label(
    monkeypatch: pytest.MonkeyPatch, policy_name: str, cleared: list[list[int]]
) -> None:
    calls: list[list[int]] = []

    async def clear(_s: Any, keys: list[int]) -> None:
        calls.append(keys)

    async def pinned(*_a: Any) -> set[int]:
        return {7}

    async def nothing(*_a: Any) -> list[Any]:
        return []

    monkeypatch.setattr(events, 'async_session_factory', lambda: contextlib.nullcontext)
    monkeypatch.setattr(events, 'project_tx', _tx)
    monkeypatch.setattr(events, 'lock_entities', nothing)
    monkeypatch.setattr(events, 'create_machine_entities', nothing)
    monkeypatch.setattr(events_repo, 'pinned_among', pinned)
    monkeypatch.setattr(events_repo, 'delete_entities', nothing)
    monkeypatch.setattr(events_repo, 'clear_labels', clear)
    monkeypatch.setattr(events_repo, 'write_details', nothing)
    stored = [events_repo.StoredSpan(7, 'event', START, END)]
    asyncio.run(
        events._reconcile(
            PROJECT, 5, Segmentation((), ()), stored, {7: {101}}, frozenset({7}), [], policy_name
        )
    )
    assert calls == cleared
