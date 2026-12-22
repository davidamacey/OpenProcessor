"""The neighbours of a photo in the lists no filter alone describes (a search, a track) and the order
of the lists a filter describes. The statements are the search's and the track page's own, so these
tests stub the reads and check what is made of them; the database tests are in ``test_timeline.py``."""

from __future__ import annotations

import datetime as dt
import uuid
from contextlib import asynccontextmanager
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any, cast

import pytest

from src.config.project_context import project_api_base
from src.db.queries.library_filter import ORDERS, LibraryScope
from src.db.repos.photo_reads import PictureRef
from src.domain import colours as palette
from src.domain.library_filter import LibraryFilterSpec
from src.domain.list_totals import Total
from src.domain.wire_ids import to_wire
from src.schemas.curation.library_organise import MAX_REACH, NeighboursQuery
from src.schemas.curation.privacy_display import RedactBox
from src.services.library import albums, neighbours, search, timeline
from src.services.privacy.redact_boxes import PhotoRedaction
from tests._fake_args import fake_session


if TYPE_CHECKING:
    from collections.abc import AsyncIterator


PROJECT = uuid.uuid4()
SESSION = cast('Any', None)
ENCODER = search.TextEncoder(lambda _space: None, None)
UUIDS = {key: uuid.UUID(int=key) for key in (10, 20, 30, 40)}
WIRE = {key: to_wire(u) for key, u in UUIDS.items()}
KINDS = {30: 'video'}
ALBUM = str(uuid.UUID(int=7))
KEY = {key: f'{key:012x}' for key in UUIDS}
IMOHASH = {key: bytes([key]) * 16 for key in UUIDS}

pytestmark = pytest.mark.usefixtures('bound_library')

COLOUR_TERM_MESSAGE = 'colour takes a colour name'  # uk-ok: names the colour term
SERVED_NAMES = 'black, white, grey, red'  # uk-ok: the served colour names


@asynccontextmanager
async def _tx(_session: Any, _project: Any) -> AsyncIterator[None]:
    yield


def _url(key: int, key_of: dict[int, str] = KEY) -> str:
    """The served thumbnail of photo ``key`` in the project the test binds: the id and ``c=<key>``."""
    return f'{project_api_base()}/images/{WIRE[key]}/thumbnail?c={key_of[key]}'


def _preview(key: int, key_of: dict[int, str] = KEY) -> str:
    """The served preview of photo ``key``: what the viewer loads ahead of a step."""
    return f'{project_api_base()}/library/photos/{WIRE[key]}/preview?c={key_of[key]}'


def test_the_order_of_the_list_reaches_the_spec_of_a_filter_context() -> None:
    f = LibraryFilterSpec()
    assert timeline.context_spec('timeline', f).order == 'taken'
    assert timeline.context_spec('timeline', f, 'added').order == 'added'
    album = str(uuid.uuid4())
    assert timeline.context_spec(f'smart_album:{album}', f, 'added').order == 'added'


def test_a_colour_context_is_that_colours_list_by_strength_whatever_the_grid_order() -> None:
    f = LibraryFilterSpec()
    for order in ('taken', 'added'):
        spec = timeline.context_spec('colour:red', f, order)
        assert (spec.order, spec.order_key, spec.filter) == ('colour', palette.index_of('red'), f)


def test_a_colour_context_needs_a_served_colour_and_no_colour_term_in_the_filter() -> None:
    f = LibraryFilterSpec()
    with pytest.raises(
        ValueError, match=COLOUR_TERM_MESSAGE
    ):  # uk-ok: the served colour names and filter term
        timeline.context_spec('colour', f)
    with pytest.raises(
        ValueError, match=SERVED_NAMES
    ):  # uk-ok: the served colour names and filter term
        timeline.context_spec('colour:teal', f)
    with pytest.raises(ValueError, match='names a color too'):
        timeline.context_spec('colour:red', LibraryFilterSpec(colour=('blue',)))


def test_the_neighbour_query_takes_the_order_and_the_search_terms() -> None:
    q = NeighboursQuery(context='search', q='beach', order='added', favourite=True)
    assert (q.context, q.q, q.order, q.example_image_id) == ('search', 'beach', 'added', None)
    with pytest.raises(ValueError, match='order'):
        NeighboursQuery(order='alphabetical')


def test_the_reach_is_one_by_default_and_bounded() -> None:
    assert NeighboursQuery().reach == 1
    assert NeighboursQuery(reach=MAX_REACH).reach == MAX_REACH
    for bad in (0, -1, MAX_REACH + 1):
        with pytest.raises(ValueError, match='reach'):
            NeighboursQuery(reach=bad)


def _ranked(monkeypatch: pytest.MonkeyPatch, keys: list[int], *, bounded: bool = False) -> None:
    async def prepared(*_a: Any) -> Any:
        return search._Prepared('beach', cast('Any', object()), None, None)

    async def ranked_in(*_a: Any, **_k: Any) -> Any:
        return search.Ranked(keys, {}, bounded), 'beach'

    async def scope_for(*_a: Any) -> Any:
        return None

    async def photo_key(_s: Any, _p: Any, image_id: str) -> int:
        return next(k for k, w in WIRE.items() if w == image_id)

    async def pin_pictures(_s: Any, photo_keys: list[int]) -> dict[int, PictureRef]:
        return {k: PictureRef(WIRE[k], KEY[k]) for k in photo_keys}

    monkeypatch.setattr(search, '_prepare', prepared)
    monkeypatch.setattr(search, '_ranked_in', ranked_in)
    monkeypatch.setattr(search, 'project_tx', _tx)
    monkeypatch.setattr(search.timeline, 'scope_for', scope_for)
    monkeypatch.setattr(search.timeline, 'photo_key', photo_key)

    async def pin_media_kinds(_s: Any, photo_keys: list[int]) -> dict[int, str]:
        return {k: KINDS.get(k, 'photo') for k in photo_keys}

    monkeypatch.setattr(search, 'pin_pictures', pin_pictures)
    monkeypatch.setattr(search, 'pin_media_kinds', pin_media_kinds)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ('own', 'previous', 'following', 'position'),
    [(20, 10, 30, 1), (10, None, 20, 0), (30, 20, None, 2)],
)
async def test_a_search_steps_through_its_ranked_list(
    monkeypatch: pytest.MonkeyPatch,
    own: int,
    previous: int | None,
    following: int | None,
    position: int,
) -> None:
    _ranked(monkeypatch, [10, 20, 30])
    got = await search.search_neighbours(
        SESSION, PROJECT, WIRE[own], NeighboursQuery(context='search', q='beach'), ENCODER
    )
    assert got.before == ([] if previous is None else [WIRE[previous]])
    assert got.after == ([] if following is None else [WIRE[following]])
    assert got.before_thumbnail_urls == ([] if previous is None else [_url(previous)])
    assert got.after_thumbnail_urls == ([] if following is None else [_url(following)])
    assert got.before_preview_urls == ([] if previous is None else [_preview(previous)])
    assert got.after_preview_urls == ([] if following is None else [_preview(following)])
    assert (got.position, got.total, got.total_capped) == (position, 3, False)


@pytest.mark.asyncio
async def test_a_search_says_which_neighbour_is_a_video(monkeypatch: pytest.MonkeyPatch) -> None:
    _ranked(monkeypatch, [10, 20, 30])
    got = await search.search_neighbours(
        SESSION, PROJECT, WIRE[20], NeighboursQuery(context='search', q='beach'), ENCODER
    )
    assert (got.before_kinds, got.after_kinds) == (['photo'], ['video'])


@pytest.mark.asyncio
async def test_a_search_serves_the_window_from_one_ranking(monkeypatch: pytest.MonkeyPatch) -> None:
    ranked_calls: list[int] = []
    _ranked(monkeypatch, [10, 20, 30, 40])
    inner = search._ranked_in

    async def counted(*a: Any, **k: Any) -> Any:
        ranked_calls.append(1)
        return await inner(*a, **k)

    monkeypatch.setattr(search, '_ranked_in', counted)
    q = NeighboursQuery(context='search', q='beach', reach=3)
    got = await search.search_neighbours(SESSION, PROJECT, WIRE[30], q, ENCODER)
    assert (got.before, got.after, got.position) == ([WIRE[20], WIRE[10]], [WIRE[40]], 2)
    assert len(ranked_calls) == 1


@pytest.mark.asyncio
async def test_a_photo_the_search_leaves_out_has_no_neighbours(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _ranked(monkeypatch, [10, 20])
    got = await search.search_neighbours(
        SESSION, PROJECT, WIRE[40], NeighboursQuery(context='search', q='beach'), ENCODER
    )
    assert (got.before, got.after, got.position, got.total) == ([], [], None, 2)


@pytest.mark.asyncio
async def test_a_search_cut_at_its_depth_says_its_total_is_a_floor(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _ranked(monkeypatch, [10, 20], bounded=True)
    got = await search.search_neighbours(
        SESSION, PROJECT, WIRE[10], NeighboursQuery(context='search', q='beach'), ENCODER
    )
    assert (got.total, got.total_capped) == (2, True)


@pytest.mark.asyncio
async def test_a_search_with_words_and_an_example_is_refused() -> None:
    q = NeighboursQuery(context='search', q='a', example_image_id=str(uuid.uuid4()))
    with pytest.raises(ValueError, match='not both'):
        await search.search_neighbours(SESSION, PROJECT, WIRE[10], q, ENCODER)


def _track(
    monkeypatch: pytest.MonkeyPatch, along: list[int], *, found: bool = True
) -> dict[str, Any]:
    seen: dict[str, Any] = {}

    async def track_by_id(_s: Any, _p: Any, track_id: uuid.UUID) -> Any:
        seen['track'] = track_id
        if not found:
            return None
        return {
            'min_lon': 1.0,
            'min_lat': 2.0,
            'max_lon': 3.0,
            'max_lat': 4.0,
            'start_utc': 'start',
            'end_utc': 'end',
        }

    async def photos_along(_s: Any, _p: Any, **kw: Any) -> list[dict[str, Any]]:
        seen['along'] = kw
        return [
            {
                'photo_key': k,
                'image_id': UUIDS[k],
                'content_sha256': None,
                'imohash': IMOHASH[k],
                'media_kind': KINDS.get(k, 'photo'),
            }
            for k in along
        ]

    monkeypatch.setattr(neighbours, 'track_by_id', track_by_id)
    monkeypatch.setattr(neighbours, 'photos_along', photos_along)
    monkeypatch.setattr(neighbours, 'project_tx', _tx)
    return seen


@pytest.mark.asyncio
async def test_a_track_steps_through_the_photos_taken_along_it(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    seen = _track(monkeypatch, [10, 20, 30])
    track = uuid.uuid4()
    got = await neighbours.track_neighbours(SESSION, PROJECT, WIRE[20], to_wire(track), 1)
    assert (got.before, got.after, got.position) == ([WIRE[10]], [WIRE[30]], 1)
    track_keys = {
        k: IMOHASH[k].hex()[:12] for k in IMOHASH
    }  # no content hash: the file fingerprint
    assert got.before_thumbnail_urls == [_url(10, track_keys)]
    assert got.after_thumbnail_urls == [_url(30, track_keys)]
    assert got.before_preview_urls == [_preview(10, track_keys)]
    assert got.after_preview_urls == [_preview(30, track_keys)]
    assert (got.total, got.total_capped) == (3, False)
    assert seen['track'] == track
    assert (got.before_kinds, got.after_kinds) == (['photo'], ['video'])
    assert seen['along']['box'] == (1.0, 2.0, 3.0, 4.0)  # the box and span of the track's own page
    ends = await neighbours.track_neighbours(SESSION, PROJECT, WIRE[10], to_wire(track), 1)
    assert (ends.before, ends.position) == ([], 0)


@pytest.mark.asyncio
async def test_a_track_serves_the_whole_reach_in_one_read(monkeypatch: pytest.MonkeyPatch) -> None:
    seen = _track(monkeypatch, [10, 20, 30, 40])
    got = await neighbours.track_neighbours(SESSION, PROJECT, WIRE[30], to_wire(uuid.uuid4()), 5)
    assert (got.before, got.after) == ([WIRE[20], WIRE[10]], [WIRE[40]])
    assert len(seen) == 2  # the track and its photos, each read once


@pytest.mark.asyncio
async def test_a_photo_taken_elsewhere_has_no_place_on_the_track(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _track(monkeypatch, [10, 20])
    got = await neighbours.track_neighbours(SESSION, PROJECT, WIRE[40], to_wire(uuid.uuid4()), 3)
    assert (got.before, got.after, got.position, got.total) == ([], [], None, 2)


@pytest.mark.asyncio
async def test_a_full_track_list_says_there_may_be_more(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(neighbours, 'PHOTOS_ALONG_MAX', 2)
    _track(monkeypatch, [10, 20])
    got = await neighbours.track_neighbours(SESSION, PROJECT, WIRE[10], to_wire(uuid.uuid4()), 1)
    assert (got.total, got.total_capped) == (2, True)


@pytest.mark.asyncio
async def test_a_track_the_library_does_not_hold_is_refused(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _track(monkeypatch, [], found=False)
    with pytest.raises(ValueError, match='not in this library'):
        await neighbours.track_neighbours(SESSION, PROJECT, WIRE[10], to_wire(uuid.uuid4()), 1)
    with pytest.raises(ValueError, match='is not a track id'):
        await neighbours.track_neighbours(SESSION, PROJECT, WIRE[10], 'nope', 1)
    with pytest.raises(timeline.PhotoNotInLibraryError):
        await neighbours.track_neighbours(SESSION, PROJECT, 'nope', to_wire(uuid.uuid4()), 1)


@pytest.mark.asyncio
async def test_the_context_names_the_reader(monkeypatch: pytest.MonkeyPatch) -> None:
    calls: list[str] = []
    answer = SimpleNamespace()

    async def by_search(*_a: Any) -> Any:
        calls.append('search')
        return answer

    async def by_track(_s: Any, _p: Any, _i: str, track_id: str, reach: int) -> Any:
        calls.append(f'track:{track_id}:{reach}')
        return answer

    async def by_filter(*_a: Any) -> Any:
        calls.append('timeline')
        return answer

    monkeypatch.setattr(neighbours.search, 'search_neighbours', by_search)
    monkeypatch.setattr(neighbours, 'track_neighbours', by_track)
    monkeypatch.setattr(neighbours.timeline, 'neighbours', by_filter)
    for context in ('search', 'track:abc', 'timeline', 'smart_album:x'):
        await neighbours.neighbours(
            SESSION, PROJECT, 'i', NeighboursQuery(context=context, reach=7), ENCODER
        )
    assert calls == ['search', 'track:abc:7', 'timeline', 'timeline']


def test_a_context_no_reader_knows_is_refused() -> None:
    f = LibraryFilterSpec()
    for context in ('search:token', 'album:7', 'track'):
        with pytest.raises(ValueError, match='is not one of'):
            timeline.context_spec(context, f)


class _Rows:
    def __init__(self, keys: list[int]) -> None:
        self._keys = keys

    def all(self) -> list[tuple[int, ...]]:
        return [(k,) for k in self._keys]


class _RecordingSession:
    """Answers each read of the rows before a photo from ``segments`` in turn, and records it."""

    def __init__(self, segments: list[list[int]]) -> None:
        self._segments = segments
        self.sql: list[str] = []
        self.params: list[dict[str, Any]] = []

    async def execute(self, statement: Any, params: dict[str, Any]) -> _Rows:
        self.sql.append(str(statement))
        self.params.append(params)
        return _Rows(self._segments[len(self.sql) - 1][: params['reach']])


def _built() -> Any:
    sort = ORDERS['taken'].sort
    return SimpleNamespace(
        where=('s.project_id = :p',), params={'p': 1}, sort=sort, segments=('v', 'n'), joins=''
    )


@pytest.mark.asyncio
async def test_the_photos_before_a_dated_one_are_one_statement_with_the_reach_as_limit() -> None:
    session = _RecordingSession([[5, 4, 3]])
    got = await timeline._before(
        fake_session(session), _built(), [dt.datetime(2020, 1, 1, tzinfo=dt.UTC), 99], 3
    )
    assert got == [5, 4, 3]
    assert len(session.sql) == 1
    assert session.params[0]['reach'] == 3
    assert 'LIMIT :reach' in session.sql[0]


@pytest.mark.asyncio
async def test_the_photos_before_an_undated_one_continue_into_the_dated_segment() -> None:
    session = _RecordingSession([[9, 8], [7, 6, 5]])
    got = await timeline._before(fake_session(session), _built(), [None, 99], 4)
    assert got == [9, 8, 7, 6]
    assert [p['reach'] for p in session.params] == [4, 2]  # the second read takes only what is left


@pytest.mark.asyncio
async def test_a_full_undated_read_stops_before_the_dated_segment() -> None:
    session = _RecordingSession([[9, 8, 7]])
    got = await timeline._before(fake_session(session), _built(), [None, 99], 3)
    assert got == [9, 8, 7]
    assert len(session.sql) == 1


class _Statements:
    """Records every statement the walk of a list sends."""

    def __init__(self, monkeypatch: pytest.MonkeyPatch) -> None:
        self.sql: list[str] = []

        async def first_mapping(_s: Any, sql: str, _p: Any) -> dict[str, Any]:
            self.sql.append(sql)
            return {'photo_key': 20, 'k0': 2.0, 'k1': 20}

        async def mapping_rows(_s: Any, sql: str, _p: Any) -> list[dict[str, Any]]:
            self.sql.append(sql)
            return []

        async def all_rows(_s: Any, sql: str, _p: Any) -> list[tuple[int]]:
            self.sql.append(sql)
            return []

        async def capped_count(_s: Any, sql: str, _p: Any, _ms: int) -> int:
            self.sql.append(sql)
            return 1

        async def scope_for(*_a: Any) -> Any:
            return LibraryScope(project_id=PROJECT, location_policy='store')

        async def count(*_a: Any) -> Total:
            return Total(3)

        async def photo_key(*_a: Any) -> int:
            return 20

        async def nothing(*_a: Any) -> dict[int, Any]:
            return {}

        for name, fake in (
            ('first_mapping', first_mapping),
            ('all_rows', all_rows),
            ('capped_count', capped_count),
            ('scope_for', scope_for),
            ('photo_key', photo_key),
            ('pin_pictures', nothing),
            ('pin_media_kinds', nothing),
            ('covers_by_key', nothing),
            ('project_tx', _tx),
        ):
            monkeypatch.setattr(timeline, name, fake)
        monkeypatch.setattr(timeline.query, 'mapping_rows', mapping_rows)
        monkeypatch.setattr(timeline.query, 'count', count)


def _album(monkeypatch: pytest.MonkeyPatch, sort: str) -> None:
    async def album_row(*_a: Any) -> Any:
        return SimpleNamespace(sort=sort, entity_key=42)

    monkeypatch.setattr(albums, 'album_row', album_row)
    monkeypatch.setattr(albums, 'project_tx', _tx)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ('context', 'join'),
    [(f'album:{ALBUM}', 'JOIN membership_state m'), ('colour:red', 'JOIN photo_colours pc')],
)
async def test_every_read_of_a_list_in_an_order_over_another_table_joins_it(
    monkeypatch: pytest.MonkeyPatch, context: str, join: str
) -> None:
    _album(monkeypatch, 'position')
    sent = _Statements(monkeypatch)
    await neighbours.neighbours(
        SESSION, PROJECT, WIRE[20], NeighboursQuery(context=context), ENCODER
    )
    assert len(sent.sql) >= 4  # the photo's own row, after, before, position
    assert [sql for sql in sent.sql if join not in sql] == []


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ('sort', 'order_by'),
    [
        ('position', 'ORDER BY m.position ASC'),
        ('taken_asc', 'ORDER BY s.taken_local ASC'),
        ('taken_desc', 'ORDER BY s.taken_local DESC'),
    ],
)
async def test_an_album_context_walks_the_album_in_its_own_order_whatever_the_grid_order(
    monkeypatch: pytest.MonkeyPatch, sort: str, order_by: str
) -> None:
    _album(monkeypatch, sort)
    sent = _Statements(monkeypatch)
    await neighbours.neighbours(
        SESSION,
        PROJECT,
        WIRE[20],
        NeighboursQuery(context=f'album:{ALBUM}', order='added'),
        ENCODER,
    )
    assert any(order_by in sql for sql in sent.sql)


FACE = RedactBox(kind='face', style='blur', box=[0.1, 0.1, 0.3, 0.3])


class _Covers:
    """Stands in for the privacy read of the pictures a window serves: photo 10 carries a box, photo 30 is pending."""

    def __init__(self, monkeypatch: pytest.MonkeyPatch, *modules: Any) -> None:
        self.asked: list[list[int]] = []
        for module in modules:
            monkeypatch.setattr(module, 'covers_by_key', self.read)

    async def read(self, _s: Any, _p: Any, keys: Any) -> dict[int, PhotoRedaction]:
        self.asked.append(sorted(keys))
        return {k: PhotoRedaction((FACE,) if k == 10 else (), pending=k == 30) for k in keys}


@pytest.mark.asyncio
async def test_a_search_window_serves_what_is_drawn_over_each_thumbnail_from_one_read(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _ranked(monkeypatch, [10, 20, 30])
    covers = _Covers(monkeypatch, search)
    got = await search.search_neighbours(
        SESSION, PROJECT, WIRE[20], NeighboursQuery(context='search', q='beach'), ENCODER
    )
    assert covers.asked == [[10, 30]], 'one read, for the two neighbors served'
    assert [(r.redact, r.redact_pending) for r in got.before_redactions] == [([FACE], False)]
    assert [(r.redact, r.redact_pending) for r in got.after_redactions] == [([], True)]


@pytest.mark.asyncio
async def test_a_track_window_serves_what_is_drawn_over_each_thumbnail_from_one_read(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _track(monkeypatch, [10, 20, 30, 40])
    covers = _Covers(monkeypatch, neighbours)
    got = await neighbours.track_neighbours(SESSION, PROJECT, WIRE[20], to_wire(uuid.uuid4()), 1)
    assert covers.asked == [[10, 30]], 'only the window, not every photo of the track'
    assert [(r.redact, r.redact_pending) for r in got.before_redactions] == [([FACE], False)]
    assert [(r.redact, r.redact_pending) for r in got.after_redactions] == [([], True)]
    assert len(got.before_redactions) == len(got.before_thumbnail_urls)
