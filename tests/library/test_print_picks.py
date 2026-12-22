"""Which photos a print holds (lane L-SRC).

Offline: the statements are answered by a small world of photos, so each test reads one rule of the choice.
The world applies the two eligibility rules the way the database does: ``Eligibility.where`` removes a
blurry photo, a screenshot and the lower photo of a stack as well as the hidden and the excluded;
``Eligibility.where_added`` removes only the hidden and the excluded. The statements' plans are in
``tests/db/test_prints_plans.py``.
"""

from __future__ import annotations

import asyncio
import datetime as dt
import decimal
import uuid
from collections.abc import AsyncIterator, Sequence
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any

import numpy as np
import pytest
from _exclusion_worlds import create_person_rule, make_world
from _memories_world import bound, meanings_off

from src.db.repos import library_place_reads
from src.db.session import async_session_factory
from src.domain.framing import PhotoSubject
from src.domain.memory_selection import Shot
from src.schemas.curation.library_organise import LibrarySelection
from src.schemas.curation.library_prints import PrintRange, PrintSource
from src.schemas.curation.memories_profile import MemoriesProfileBody
from src.services.library.memories.eligibility import Eligibility
from src.services.library.memories.shots import Pool
from src.services.library.memories.shown_titles import ShownTitles
from src.services.library.prints import captions, picks
from tests._fake_args import fake_session


if TYPE_CHECKING:
    from src.schemas.curation.library_prints import PrintKind


PROJECT = uuid.UUID(int=12)
MACHINE = ('MACHINE',)
ADDED = ('ADDED',)
ELIGIBLE = Eligibility(MACHINE, {}, '1.0', ADDED)
START = dt.datetime.combine(dt.date(2019, 6, 3), dt.time(9))
ENCODERS = [pytest.param(1024, id='pe'), pytest.param(512, id='mobileclip')]
"""The frame vector length of each image encoder: the choice reads either."""
ALL_KINDS = ['book', 'calendar', 'prints', 'collage', 'contact_sheet']


@dataclass
class Photo:
    key: int
    taken: dt.datetime
    quality: float = 0.5
    machine: bool = True
    """Passes ``Eligibility.where``."""
    added: bool = True
    """Passes ``Eligibility.where_added``."""
    vector: np.ndarray | None = None
    favourite: bool = False
    sharpness: float | None = None
    """The stored sharpness; ``None``: never measured."""
    watermarked: bool = False
    """A stored text line names a stock agency."""


@dataclass
class World:
    dim: int
    photos: dict[int, Photo] = field(default_factory=dict)
    album_order: list[int] = field(default_factory=list)
    resolved: list[int] = field(default_factory=list)
    asked: dict[str, Any] = field(default_factory=dict)
    calls: dict[str, int] = field(default_factory=dict)

    def add(self, key: int, taken: dt.datetime, **kw: Any) -> Photo:
        vec = np.zeros(self.dim, dtype=np.float32)
        vec[key % self.dim] = 1.0
        photo = Photo(key, taken, vector=kw.pop('vector', vec), **kw)
        self.photos[key] = photo
        return photo

    def hit(self, name: str) -> None:
        self.calls[name] = self.calls.get(name, 0) + 1


@pytest.fixture(params=ENCODERS)
def world(request: pytest.FixtureRequest, monkeypatch: pytest.MonkeyPatch) -> World:
    w = World(dim=request.param)
    patch = monkeypatch.setattr

    async def eligibility(*_a: Any) -> Eligibility:
        w.hit('eligibility')
        return ELIGIBLE

    @asynccontextmanager
    async def tx(session: Any, _project: Any) -> AsyncIterator[Any]:
        yield session

    async def eligible_among(
        _s: Any, _p: Any, keys: Sequence[int], where: Sequence[str], _params: Any, **_k: Any
    ) -> set[int]:
        w.hit('eligible_among')
        w.asked.setdefault('rules', set()).add(tuple(where))
        flag = 'machine' if tuple(where) == MACHINE else 'added'
        return {k for k in keys if k in w.photos and getattr(w.photos[k], flag)}

    async def photo_facts(_s: Any, _p: Any, keys: Sequence[int]) -> list[Any]:
        w.hit('photo_facts')
        return [
            SimpleNamespace(
                photo_key=k,
                taken_local=w.photos[k].taken,
                sharpness=w.photos[k].sharpness,
                exposure=None,
            )
            for k in keys
        ]

    async def blur_limit(*_a: Any) -> float:
        return 100.0

    async def watermarked_among(_s: Any, _p: Any, keys: Sequence[int], pattern: str) -> set[int]:
        w.hit('watermarked_among')
        w.asked['watermark_pattern'] = pattern
        return {k for k in keys if k in w.photos and w.photos[k].watermarked}

    async def load_profile(*_a: Any) -> MemoriesProfileBody:
        return MemoriesProfileBody()

    async def shots_of(_s: Any, _p: Any, keys: Sequence[int], *_a: Any) -> Pool:
        w.hit('shots_of')
        w.asked['pooled'] = list(keys)
        return Pool(
            tuple(
                Shot(
                    k,
                    w.photos[k].taken,
                    w.photos[k].quality,
                    favourite=w.photos[k].favourite,
                    vector=w.photos[k].vector,
                )
                for k in keys
            ),
            {},
        )

    async def keys_by_image_id(_s: Any, _p: Any, ids: Sequence[str]) -> dict[str, int]:
        return {i: int(i.removeprefix('img')) for i in ids}

    async def pin_image_ids(_s: Any, keys: Sequence[int]) -> dict[int, str]:
        w.hit('pin_image_ids')
        return {k: f'img{k}' for k in keys}

    async def photo_subjects(_s: Any, _p: Any, keys: Sequence[int]) -> dict[int, PhotoSubject]:
        w.hit('photo_subjects')
        return {k: PhotoSubject(4000, 3000, faces=((0.4, 0.2, 0.5, 0.35),)) for k in keys}

    async def album_row(_s: Any, _p: Any, album_id: str) -> Any:
        w.asked['album'] = album_id
        return SimpleNamespace(entity_key=77, name='Lisbon')

    async def members_in_order(_s: Any, album: int) -> list[tuple[int, decimal.Decimal]]:
        w.asked['album_key'] = album
        return [(k, decimal.Decimal(i)) for i, k in enumerate(w.album_order)]

    async def selection_scope(_s: Any, _p: Any, selection: LibrarySelection) -> object:
        w.asked['selection'] = selection
        return object()

    async def resolve_selection(
        _s: Any, _scope: Any, _selection: LibrarySelection, **_k: Any
    ) -> AsyncIterator[Any]:
        for i in range(0, len(w.resolved), 1_000):
            yield SimpleNamespace(photo_keys=tuple(w.resolved[i : i + 1_000]))

    patch(picks, 'eligibility', eligibility)
    patch(picks, 'project_tx', tx)
    patch(picks.reads, 'eligible_among', eligible_among)
    patch(picks.reads, 'photo_facts', photo_facts)
    patch(picks.culling_profile, 'blur_limit', blur_limit)
    patch(picks.print_source_reads, 'watermarked_among', watermarked_among)
    patch(picks, 'load_profile', load_profile)
    patch(picks, 'shots_of', shots_of)
    patch(picks, 'photo_keys_by_image_id', keys_by_image_id)
    patch(picks, 'pin_image_ids', pin_image_ids)
    patch(picks, 'photo_subjects', photo_subjects)
    patch(picks.albums, 'album_row', album_row)
    patch(picks.library_albums, 'members_in_order', members_in_order)
    patch(picks, 'selection_scope', selection_scope)
    patch(picks.query, 'resolve_selection', resolve_selection)
    return w


def _picks(
    source: PrintSource, kind: PrintKind = 'book', capacity: int = 100
) -> list[picks.PrintPick]:
    return asyncio.run(picks.picks_for(fake_session(), PROJECT, source, kind, capacity))


def _album(w: World, n: int, *, spread: dt.timedelta = dt.timedelta(minutes=10)) -> PrintSource:
    for i in range(n):
        w.add(i + 1, START + i * spread)
    w.album_order = list(reversed(range(1, n + 1)))
    return PrintSource(album_id='5b0e2d1a-7c4f-4e6b-9a3d-1f8c6e2b4a70')


# --- a memory -----------------------------------------------------------------------------------


def _memory(
    w: World, chapters: dict[int, list[int]], *, cover: int, caption: dict[int, str]
) -> Any:
    for keys in chapters.values():
        for k in keys:
            w.add(k, START + dt.timedelta(minutes=k))
    return SimpleNamespace(
        chapters=[
            SimpleNamespace(
                idx=idx,
                title=f'Chapter {idx}',
                caption=None,
                photos=[
                    SimpleNamespace(
                        image_id=f'img{k}',
                        caption=caption.get(k),
                        role='cover' if k == cover else 'member',
                    )
                    for k in keys
                ],
            )
            for idx, keys in chapters.items()
        ]
    )


@pytest.fixture
def served(world: World, monkeypatch: pytest.MonkeyPatch) -> dict[str, Any]:
    box: dict[str, Any] = {}

    async def get_memory(_s: Any, _p: Any, memory_id: str) -> Any:
        world.asked['memory'] = memory_id
        return box['memory']

    monkeypatch.setattr(picks, 'get_memory', get_memory)
    return box


def test_a_book_of_a_memory_holds_exactly_its_served_photos_in_order(
    world: World, served: dict[str, Any]
) -> None:
    served['memory'] = _memory(world, {0: [5, 1, 3], 4: [9, 2]}, cover=3, caption={9: 'The beach'})
    got = _picks(PrintSource(memory_id='m-1'))
    assert [p.photo_key for p in got] == [5, 1, 3, 9, 2]
    assert [(p.chapter, p.chapter_title) for p in got] == [(0, 'Chapter 0')] * 3 + [
        (4, 'Chapter 4')
    ] * 2
    assert [p.image_id for p in got] == ['img5', 'img1', 'img3', 'img9', 'img2']
    assert [p.photo_key for p in got if p.cover] == [3]
    assert [p.caption for p in got] == [None, None, None, 'The beach', None]
    assert (got[0].width, got[0].height) == (4000, 3000)
    assert world.asked['memory'] == 'm-1'
    assert 'shots_of' not in world.calls  # the memory's own choice stands: no new one
    assert 'eligibility' not in world.calls


def test_a_memory_above_the_capacity_is_chosen_from_like_an_album(
    world: World, served: dict[str, Any]
) -> None:
    keys = list(range(1, 31))
    served['memory'] = _memory(
        world, {0: keys[:10], 1: keys[10:20], 2: keys[20:]}, cover=1, caption={}
    )
    got = _picks(PrintSource(memory_id='m-1'), capacity=12)
    assert 0 < len(got) <= 12
    assert [p.photo_key for p in got] == sorted(p.photo_key for p in got)  # the memory's order
    assert sum(p.cover for p in got) == 1
    assert world.calls['shots_of'] == 1


def test_the_choice_for_a_print_leans_to_the_sharper_of_near_equal_photos() -> None:
    grainy = Shot(1, START, 0.60, sharpness=0.2)
    sharp = Shot(2, START + dt.timedelta(hours=5), 0.58, sharpness=0.9)
    chosen = picks._choose(Pool((grainy, sharp), {}), 1, MemoriesProfileBody())
    assert [p.shot.photo_key for p in chosen.picks] == [2]


def test_the_choice_for_a_print_prefers_a_photo_whose_face_the_frame_does_not_cut() -> None:
    cut = Shot(1, START, 0.62, faces=((0.0, 0.2, 0.1, 0.4),))
    clean = Shot(2, START + dt.timedelta(hours=5), 0.58, faces=((0.4, 0.2, 0.5, 0.4),))
    chosen = picks._choose(Pool((cut, clean), {}), 1, MemoriesProfileBody())
    assert [p.shot.photo_key for p in chosen.picks] == [2]
    both = picks._choose(Pool((cut, clean), {}), 2, MemoriesProfileBody())
    assert sorted(p.shot.photo_key for p in both.picks) == [
        1,
        2,
    ]  # it is only left out when the pool allows


def test_a_photo_carrying_a_stock_agency_mark_is_not_in_a_book_of_a_memory(
    world: World, served: dict[str, Any]
) -> None:
    served['memory'] = _memory(world, {0: [1, 2, 3], 1: [4, 5]}, cover=2, caption={})
    world.photos[2].watermarked = True
    got = _picks(PrintSource(memory_id='m-1'))
    assert [p.photo_key for p in got] == [1, 3, 4, 5]
    assert sum(p.cover for p in got) == 1  # the cover was the marked photo: the first stands in
    assert 'shutterstock' in world.asked['watermark_pattern']
    assert world.calls['watermarked_among'] == 1


@pytest.mark.parametrize(('kind', 'kept'), [('book', False), ('calendar', False), ('prints', True)])
def test_the_machines_choice_leaves_out_a_marked_photo_and_a_persons_own_choice_keeps_it(
    world: World, kind: PrintKind, kept: bool
) -> None:
    source = _album(world, 12)
    world.photos[4].watermarked = True
    got = _picks(source, kind, 100)
    assert (4 in [p.photo_key for p in got]) is kept
    assert len(got) == (12 if kept else 11)


def test_a_pick_carries_the_photos_sharpness_quality_and_neutral_when_never_measured(
    world: World,
) -> None:
    source = _album(world, 3)
    world.photos[1].sharpness = 0.0
    world.photos[2].sharpness = 1000.0
    by_key = {p.photo_key: p for p in _picks(source, 'book', 100)}
    assert by_key[1].sharpness == 0.0
    assert by_key[2].sharpness == 1.0
    assert by_key[3].sharpness == 0.5


# --- an album -----------------------------------------------------------------------------------


def test_an_album_of_500_with_a_capacity_of_120_gives_120_eligible_photos_in_album_order(
    world: World,
) -> None:
    source = _album(world, 500)
    for key in range(50, 501, 50):  # hidden, trashed or of an excluded person: in neither rule
        world.photos[key].machine = world.photos[key].added = False
    for key in range(7, 501, 37):  # too blurry, or a screenshot: only the machine rule removes them
        world.photos[key].machine = False
    got = _picks(source, 'book', 120)
    keys = [p.photo_key for p in got]
    assert len(keys) == 120
    assert len(set(keys)) == 120
    assert all(world.photos[k].machine for k in keys)
    assert keys == sorted(keys, key=world.album_order.index)
    assert world.asked['album'] == '5b0e2d1a-7c4f-4e6b-9a3d-1f8c6e2b4a70'
    assert world.asked['album_key'] == 77
    assert sum(p.cover for p in got) == 1


def test_an_album_below_the_capacity_keeps_every_eligible_photo_in_its_order(
    world: World,
) -> None:
    source = _album(world, 40)
    got = _picks(source, 'book', 120)
    assert [p.photo_key for p in got] == world.album_order


def test_the_choice_reads_each_set_by_one_statement(world: World) -> None:
    source = _album(world, 300)
    _picks(source, 'book', 50)
    assert world.calls['shots_of'] == 1
    assert world.calls['pin_image_ids'] == 1
    assert world.calls['photo_subjects'] == 1
    assert world.calls['eligible_among'] == 1  # 300 keys: one chunk


def test_a_blurry_photo_a_screenshot_and_the_lower_photo_of_a_stack_are_printed_not_chosen(
    world: World,
) -> None:
    source = _album(world, 10)
    blurry, screenshot, lower, hidden = 2, 3, 4, 5
    for key in (blurry, screenshot, lower):
        world.photos[key].machine = False
    world.photos[hidden].machine = world.photos[hidden].added = False
    kinds: tuple[PrintKind, ...] = ('prints', 'collage', 'contact_sheet')
    for kind in kinds:
        kept = {p.photo_key for p in _picks(source, kind, 50)}
        assert {blurry, screenshot, lower} <= kept, kind
        assert hidden not in kept, kind
    book = {p.photo_key for p in _picks(source, 'book', 50)}
    calendar = {p.photo_key for p in _picks(source, 'calendar', 50)}
    assert not {blurry, screenshot, lower, hidden} & (book | calendar)


@pytest.mark.parametrize('kind', ALL_KINDS)
def test_a_photo_of_an_excluded_person_is_in_no_print(world: World, kind: PrintKind) -> None:
    source = _album(world, 12)
    world.photos[6].machine = world.photos[6].added = False
    assert 6 not in {p.photo_key for p in _picks(source, kind, 50)}


def test_the_pool_of_a_person_s_own_prints_reads_the_shorter_rule(world: World) -> None:
    source = _album(world, 8)
    kinds: tuple[PrintKind, ...] = ('prints', 'collage', 'contact_sheet')
    for kind in kinds:
        world.asked.pop('rules', None)
        _picks(source, kind, 50)
        assert world.asked['rules'] == {ADDED}, kind
    for kind in ('book', 'calendar'):
        world.asked.pop('rules', None)
        _picks(source, kind, 50)
        assert world.asked['rules'] == {MACHINE}, kind


def test_a_contact_sheet_keeps_every_member_in_album_order_without_a_choice(
    world: World,
) -> None:
    source = _album(world, 60)
    got = _picks(source, 'contact_sheet', 100)
    assert [p.photo_key for p in got] == world.album_order
    assert 'shots_of' not in world.calls


@pytest.mark.parametrize('how', ['same_picture_hours_apart', 'different_picture_same_minute'])
def test_one_photo_of_a_near_copy_stack_makes_the_choice(world: World, how: str) -> None:
    """The choice's similarity is the larger of the frame cosine and a time kernel: either keeps two
    photos of one stack apart, so a book never holds both."""
    source = _album(world, 30, spread=dt.timedelta(hours=2))
    first, twin = world.photos[1], world.photos[2]
    first.quality, twin.quality = 0.95, 0.94
    if how == 'same_picture_hours_apart':
        twin.vector = first.vector
    else:
        twin.taken = first.taken + dt.timedelta(minutes=1)
    got = {p.photo_key for p in _picks(source, 'book', 10)}
    assert len(got) == 10
    assert len(got & {1, 2}) == 1


# --- a range and a selection --------------------------------------------------------------------


def _two_nights(w: World) -> None:
    """Two bursts of 25 photos, ten minutes apart, each running over midnight, seventeen days apart."""
    keys = iter(range(1, 51))
    for day in (dt.date(2019, 6, 3), dt.date(2019, 6, 20)):
        first = dt.datetime.combine(day, dt.time(22))
        for i in range(25):
            w.add(next(keys), first + dt.timedelta(minutes=10 * i))
    w.resolved = sorted(w.photos)


def test_a_range_gives_time_order_chapters_and_titles_that_are_days_or_months(world: World) -> None:
    _two_nights(world)
    source = PrintSource(range=PrintRange(start='2019-06-01', end='2019-06-30'))
    got = _picks(source, 'book', 40)
    taken = [p.taken for p in got]
    assert taken == sorted(taken)
    assert {p.chapter for p in got} == {0, 1}
    assert next(p.chapter_title for p in got if p.chapter == 0) == 'June 2019'
    # two chapters of one month are not titled alike: the later one says its first day
    assert next(p.chapter_title for p in got if p.chapter == 1) == 'June 20, 2019'
    assert sum(p.cover for p in got) == 1
    chosen = world.asked['selection']
    assert (chosen.filter.taken_from, chosen.filter.taken_to) == ('2019-06-01', '2019-06-30')


def test_a_selection_is_resolved_through_the_one_query_builder(world: World) -> None:
    _two_nights(world)
    selection = LibrarySelection(image_ids=['img1', 'img2'])
    got = _picks(PrintSource(selection=selection), 'book', 40)
    assert world.asked['selection'] is selection
    assert got


def test_the_favourites_album_is_a_filter_of_the_hearted_photos(
    world: World, monkeypatch: pytest.MonkeyPatch
) -> None:
    _two_nights(world)
    monkeypatch.setattr(picks.albums, 'is_favourites', lambda _p, _id: True)
    _picks(PrintSource(album_id='5b0e2d1a-7c4f-4e6b-9a3d-1f8c6e2b4a70'), 'book', 40)
    assert world.asked['selection'].filter.visibility == 'favourites'
    assert 'album_key' not in world.asked


def test_a_range_of_prints_is_in_time_order_with_one_chapter(world: World) -> None:
    _two_nights(world)
    got = _picks(PrintSource(range=PrintRange(start='2019-06-01', end='2019-06-30')), 'prints', 100)
    assert [p.taken for p in got] == sorted(p.taken for p in got)
    assert {p.chapter for p in got} == {0}


# --- the bounds ---------------------------------------------------------------------------------


def test_a_range_above_the_pool_bound_is_refused_with_its_sentence(world: World) -> None:
    for key in range(1, picks.MAX_POOL + 2):
        world.photos[key] = Photo(key, START)
    world.resolved = sorted(world.photos)
    source = PrintSource(range=PrintRange(start='2019-01-01', end='2019-12-31'))
    with pytest.raises(picks.PrintSourceTooLargeError) as refused:
        _picks(source)
    assert refused.value.code == 'print_source_too_large'
    assert '5,000' in refused.value.sentence


def test_an_album_above_the_pool_bound_is_refused(world: World) -> None:
    world.album_order = list(range(1, picks.MAX_POOL + 2))
    with pytest.raises(picks.PrintSourceTooLargeError):
        _picks(PrintSource(album_id='5b0e2d1a-7c4f-4e6b-9a3d-1f8c6e2b4a70'))


def test_a_capacity_below_one_is_refused(world: World) -> None:
    with pytest.raises(ValueError, match='capacity'):
        _picks(_album(world, 3), 'book', 0)


def test_an_empty_source_gives_no_photo(world: World) -> None:
    source = _album(world, 5)
    for photo in world.photos.values():
        photo.machine = photo.added = False
    assert _picks(source, 'book', 10) == []


# --- the towns of a set of photos ---------------------------------------------------------------


class _Session:
    """Records every statement it is asked to run and answers with the rows it was given."""

    def __init__(self, rows: list[Any]) -> None:
        self.rows = rows
        self.asked: list[tuple[Any, dict[str, Any]]] = []

    async def execute(self, statement: Any, params: dict[str, Any]) -> list[Any]:
        self.asked.append((statement, params))
        return self.rows


def test_the_towns_of_a_set_of_photos_are_read_by_one_statement() -> None:
    session = _Session(
        [
            SimpleNamespace(photo_key=3, locality='Lisbon'),
            SimpleNamespace(photo_key=9, locality='Sintra'),
        ]
    )
    found = asyncio.run(
        library_place_reads.photo_towns(fake_session(session), PROJECT, [9, 3, 3, 12])
    )
    assert found == {3: 'Lisbon', 9: 'Sintra'}
    ((statement, params),) = session.asked
    assert statement is library_place_reads.PHOTO_TOWNS_SQL
    assert params == {'keys': [3, 9, 12], 'project': PROJECT}


def test_no_photos_ask_nothing() -> None:
    session = _Session([])
    assert asyncio.run(library_place_reads.photo_towns(fake_session(session), PROJECT, [])) == {}
    assert session.asked == []


# --- the words ----------------------------------------------------------------------------------


@dataclass
class Words:
    towns: dict[int, str] = field(default_factory=dict)
    places: list[str] = field(default_factory=lambda: ['Lisbon', 'Sintra'])
    policy: str = 'store'
    calls: dict[str, int] = field(default_factory=dict)
    asked: dict[str, Any] = field(default_factory=dict)


@pytest.fixture
def words_world(monkeypatch: pytest.MonkeyPatch) -> Words:
    w = Words()
    patch = monkeypatch.setattr

    async def eligibility(*_a: Any) -> Eligibility:
        return ELIGIBLE

    @asynccontextmanager
    async def tx(session: Any, _project: Any) -> AsyncIterator[Any]:
        yield session

    async def memory_row(_s: Any, _p: Any, memory_id: uuid.UUID, _excluded: Any) -> Any:
        w.asked['memory'] = memory_id
        return SimpleNamespace(
            entity_key=5,
            name='Summer in Lisbon',
            subtitle='with Ana',
            description=None,
            period_start=dt.date(2019, 6, 3),
            period_end=dt.date(2019, 6, 24),
        )

    async def chapters(_s: Any, _entity: int) -> list[Any]:
        return [
            SimpleNamespace(idx=0, title='Arrival', caption='The first days'),
            SimpleNamespace(idx=1, title='Beach', caption=None),
        ]

    async def album_row(*_a: Any) -> Any:
        return SimpleNamespace(name='Lisbon 2019', description='Our trip')

    async def get_settings(*_a: Any, **_k: Any) -> Any:
        return SimpleNamespace(location_policy=w.policy)

    async def as_stored(*_a: Any) -> ShownTitles:
        return ShownTitles(None)

    async def top_places(
        _s: Any, _p: Any, lo: dt.datetime, hi: dt.datetime, where: Any, _params: Any
    ) -> list[Any]:
        w.calls['top_places'] = w.calls.get('top_places', 0) + 1
        w.asked['range'] = (lo, hi, tuple(where))
        return [SimpleNamespace(name=n, key=f'locality:{n}') for n in w.places]

    async def photo_towns(_s: Any, _p: Any, keys: Sequence[int]) -> dict[int, str]:
        w.calls['photo_towns'] = w.calls.get('photo_towns', 0) + 1
        w.asked['town_keys'] = list(keys)
        return {k: t for k, t in w.towns.items() if k in keys}

    patch(captions, 'eligibility', eligibility)
    patch(captions, 'project_tx', tx)
    patch(captions.views, 'memory_row', memory_row)
    patch(captions.views, 'chapters', chapters)
    patch(captions.albums, 'album_row', album_row)
    patch(captions.albums, 'is_favourites', lambda _p, _id: False)
    patch(captions.settings_repo, 'get_settings', get_settings)
    patch(captions, 'shown_titles', as_stored)
    patch(captions.library_memory_facts, 'top_places', top_places)
    patch(captions.library_place_reads, 'photo_towns', photo_towns)
    return w


def _pick(key: int, day: dt.date) -> picks.PrintPick:
    return picks.PrintPick(
        key,
        f'img{key}',
        PhotoSubject(4000, 3000),
        dt.datetime.combine(day, dt.time(10)),
        0,
        '',
        None,
        False,
    )


PICKS = [
    _pick(1, dt.date(2019, 6, 3)),
    _pick(2, dt.date(2019, 6, 9)),
    _pick(3, dt.date(2019, 6, 24)),
]
MEMORY_ID = '2c7e9a40-8f1b-4d63-a0b5-3e6d1c9f8a72'


def _words(
    source: PrintSource, given: list[picks.PrintPick] | None = None, **kw: Any
) -> captions.PrintWords:
    return asyncio.run(
        captions.words_for(fake_session(), PROJECT, source, PICKS if given is None else given, **kw)
    )


def test_a_memory_s_title_page_and_chapter_captions_are_its_own(words_world: Words) -> None:
    got = _words(PrintSource(memory_id=MEMORY_ID))
    assert (got.title, got.subtitle) == ('Summer in Lisbon', 'with Ana')
    assert got.period == 'June 3 to June 24, 2019'
    assert dict(got.chapter_captions) == {0: 'The first days'}
    assert words_world.asked['memory'] == uuid.UUID(MEMORY_ID)


def test_the_places_of_the_title_page_are_the_towns_of_the_period_under_the_machine_rule(
    words_world: Words,
) -> None:
    got = _words(PrintSource(memory_id=MEMORY_ID))
    assert got.places == ('Lisbon', 'Sintra')
    lo, hi, where = words_world.asked['range']
    assert (lo, hi) == (
        dt.datetime.combine(dt.date(2019, 6, 3), dt.time.min),
        dt.datetime.combine(dt.date(2019, 6, 25), dt.time.min),
    )
    assert where == MACHINE
    assert words_world.calls['top_places'] == 1


def test_every_photo_s_town_is_read_by_one_call_for_the_whole_set(words_world: Words) -> None:
    words_world.towns = {1: 'Lisbon', 3: 'Sintra'}
    got = _words(PrintSource(memory_id=MEMORY_ID))
    assert words_world.calls['photo_towns'] == 1
    assert words_world.asked['town_keys'] == [1, 2, 3]
    assert got.photos[1] == captions.PhotoWords('Lisbon', 'June 3, 2019')
    assert got.photos[2] == captions.PhotoWords(None, 'June 9, 2019')
    assert got.photos[3] == captions.PhotoWords('Sintra', 'June 24, 2019')


def test_under_the_location_policy_drop_no_place_is_read_or_served(words_world: Words) -> None:
    words_world.policy = 'drop'
    words_world.towns = {1: 'Lisbon'}
    got = _words(PrintSource(memory_id=MEMORY_ID))
    assert got.places == ()
    assert all(w.place is None for w in got.photos.values())
    assert 'top_places' not in words_world.calls
    assert 'photo_towns' not in words_world.calls


def test_under_store_coarse_no_town_is_printed(words_world: Words) -> None:
    words_world.policy = 'store_coarse'
    words_world.towns = {1: 'Lisbon'}
    got = _words(PrintSource(memory_id=MEMORY_ID))
    assert got.places == ()
    assert all(w.place is None for w in got.photos.values())
    assert 'top_places' not in words_world.calls
    assert 'photo_towns' not in words_world.calls


def test_an_album_is_titled_by_its_name_and_the_period_of_its_photos(words_world: Words) -> None:
    got = _words(PrintSource(album_id='5b0e2d1a-7c4f-4e6b-9a3d-1f8c6e2b4a70'))
    assert (got.title, got.subtitle) == ('Lisbon 2019', 'Our trip')
    assert got.period == 'June 3 to June 24, 2019'


def test_a_range_is_titled_by_its_period_and_a_selection_by_the_selected_photos(
    words_world: Words,
) -> None:
    ranged = _words(PrintSource(range=PrintRange(start='2019-06-10', end='2019-06-24')))
    assert ranged.title == ranged.period == 'June 10 to June 24, 2019'
    chosen = _words(PrintSource(selection=LibrarySelection(image_ids=['img1'])))
    assert chosen.title == 'Selected photos'
    assert chosen.period == 'June 3 to June 24, 2019'


def test_the_person_s_own_title_replaces_the_source_s(words_world: Words) -> None:
    got = _words(PrintSource(memory_id=MEMORY_ID), title='For Mum')
    assert got.title == 'For Mum'
    assert got.subtitle == 'with Ana'


def test_a_print_with_no_photo_has_no_period_and_asks_for_no_town(words_world: Words) -> None:
    got = _words(PrintSource(selection=LibrarySelection(image_ids=['img1'])), given=[])
    assert got.period == ''
    assert got.places == ()
    assert got.photos == {}


# --- against a database (pending the wave run) --------------------------------------------------


@pytest.fixture
def library(pg: Any, bound_async_engine: Any, monkeypatch: pytest.MonkeyPatch) -> dict[str, Any]:
    """The eight photos of June 2019 of the exclusion world; Ana is in the first two."""
    meanings_off(monkeypatch)
    return make_world(pg)


@pytest.mark.db
@pytest.mark.asyncio
async def test_a_blocked_person_is_in_no_print_of_a_range_and_the_rest_are_in_time_order(
    library: dict[str, Any],
) -> None:
    await create_person_rule(library, 'block')
    keys = library['keys']
    source = PrintSource(range=PrintRange(start='2019-06-01', end='2019-06-30'))
    async with bound(library), async_session_factory()() as session:
        sheet = await picks.picks_for(session, library['project'], source, 'contact_sheet', 100)
        book = await picks.picks_for(session, library['project'], source, 'book', 100)
    others = set(keys) - set(keys[:2])
    assert {p.photo_key for p in sheet} == others
    assert book
    assert {p.photo_key for p in book} <= others
    assert [p.taken for p in sheet] == sorted(p.taken for p in sheet)
    assert sum(p.cover for p in book) == 1
    assert all(p.width > 0 and p.height > 0 for p in sheet)
