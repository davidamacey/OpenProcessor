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
from typing import Any

import numpy as np
import pytest

from src.domain.framing import PhotoSubject
from src.domain.memory_selection import Shot
from src.schemas.curation.library_organise import LibrarySelection
from src.schemas.curation.library_prints import PrintRange, PrintSource
from src.schemas.curation.memories_profile import MemoriesProfileBody
from src.services.library.memories.eligibility import Eligibility
from src.services.library.memories.shots import Pool
from src.services.library.prints import picks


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
        return [SimpleNamespace(photo_key=k, taken_local=w.photos[k].taken) for k in keys]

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


def _picks(source: PrintSource, kind: str = 'book', capacity: int = 100) -> list[picks.PrintPick]:
    return asyncio.run(
        picks.picks_for(None, PROJECT, source, kind, capacity)  # type: ignore[arg-type]
    )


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
    for kind in ('prints', 'collage', 'contact_sheet'):
        kept = {p.photo_key for p in _picks(source, kind, 50)}
        assert {blurry, screenshot, lower} <= kept, kind
        assert hidden not in kept, kind
    book = {p.photo_key for p in _picks(source, 'book', 50)}
    calendar = {p.photo_key for p in _picks(source, 'calendar', 50)}
    assert not {blurry, screenshot, lower, hidden} & (book | calendar)


@pytest.mark.parametrize('kind', ALL_KINDS)
def test_a_photo_of_an_excluded_person_is_in_no_print(world: World, kind: str) -> None:
    source = _album(world, 12)
    world.photos[6].machine = world.photos[6].added = False
    assert 6 not in {p.photo_key for p in _picks(source, kind, 50)}


def test_the_pool_of_a_person_s_own_prints_reads_the_shorter_rule(world: World) -> None:
    source = _album(world, 8)
    for kind in ('prints', 'collage', 'contact_sheet'):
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
