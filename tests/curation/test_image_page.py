"""The photo list service and routes: sorts, the photo parameters, the two-segment loop, the carried
counts and the locate result, over scripted reads (no database; the statements are
``tests/db/test_photo_reads.py``)."""

from __future__ import annotations

import contextlib
import datetime as dt
import uuid
from typing import TYPE_CHECKING, Any

import pytest

from curation.photo_world import BASE, ScriptedImages, card, images_client, located, page
from src.db.queries.item_filter import FilterNotMovedError, FilterScope, near_dups
from src.db.repos import photo_reads
from src.db.repos.item_reads import HiddenResult
from src.db.repos.near_dup import PhotoGroup
from src.db.repos.photo_reads import PhotoLocation
from src.domain.image_query import ImageQuery, ImageQueryError, ImageViewParams
from src.domain.item_filter import ItemFilter
from src.domain.list_totals import Total
from src.schemas.curation.images import ImageNearDup, ImagePage
from src.services.curation import image_view
from src.services.curation.list_counts import CarriedCounts
from src.services.curation.list_cursor import CursorError, decode_cursor_state


if TYPE_CHECKING:
    from fastapi.testclient import TestClient

PROJECT = uuid.UUID(int=77)
NOW = dt.datetime(2026, 9, 1, tzinfo=dt.UTC)
SESSION: Any = object()


def _row(n: int, **k: Any) -> dict[str, Any]:
    base: dict[str, Any] = {
        'k0': n, 'k1': n, 'photo_key': n, 'image_id': uuid.UUID(int=n), 'content_sha256': None,
        'imohash': bytes(16), 'source': 'disk',
        'source_identifier': None, 'storage_key': f'ab/{n}.jpg', 'width': 640, 'height': 480,
        'created_at': NOW, 'taken_local': None, 'taken_utc': None, 'located': False, 'items': 2,
        'labeled': 1, 'validated': 0, 'unlabeled': 1, 'in_holdout': 0, 'item_keys': [],
    }  # fmt: skip
    return base | k


class Reads:
    """The reads ``image_page`` makes, scripted: rows per segment, counts and what was asked."""

    def __init__(self) -> None:
        self.segments: list[Any] = []
        self.filters: list[Any] = []
        self.rows: dict[str, list[dict[str, Any]]] = {'v': [], 'n': []}
        self.counted = 0
        self.total = Total.exact(0)
        self.located = PhotoLocation(exists=False)
        self.groups: dict[int, dict[str, PhotoGroup]] = {}
        self.group_reads: list[list[int]] = []

    async def photo_groups(self, _s: Any, _p: Any, keys: Any) -> dict[int, dict[str, PhotoGroup]]:
        self.group_reads.append(sorted(keys))
        return self.groups

    async def page_rows(self, _s: Any, segment: Any, flt: Any, **kw: Any) -> list[dict[str, Any]]:
        self.segments.append((segment, kw['limit']))
        self.filters.append(flt)
        return self.rows[segment.seg][: kw['limit']]


@pytest.fixture
def reads(monkeypatch: pytest.MonkeyPatch) -> Reads:
    r = Reads()

    @contextlib.asynccontextmanager
    async def tx(_s: Any, _p: Any) -> Any:
        yield

    async def scope(_s: Any, _p: Any, _f: Any) -> FilterScope:
        return FilterScope()

    async def count(_s: Any, _p: Any, _flt: Any, *, cap: int) -> Total:
        r.counted += 1
        return r.total

    async def totals(_s: Any, _p: Any) -> Any:
        r.counted += 1
        return photo_reads.PhotoTotals(located=r.total.n, unlocated=0)

    async def hidden(*_a: Any, **_k: Any) -> HiddenResult:
        return HiddenResult(0, 0, capped=False)

    async def records(_s: Any, _keys: Any) -> list[Any]:
        return []

    async def names(_s: Any, _ids: Any) -> dict[int, tuple[str, str]]:
        return {}

    async def locate(*_a: Any, **_k: Any) -> PhotoLocation:
        return r.located

    async def wire_id(_s: Any, keys: Any) -> dict[int, str]:
        return {k: f'{k:032x}' for k in keys}

    for name, value in {
        'project_tx': tx, 'resolve_scope': scope, 'load_item_records': records,
        'current_project_id': lambda: PROJECT, 'project_api_base': lambda: '/p',
        'hidden_counts_rows': hidden,
    }.items():  # fmt: skip
        monkeypatch.setattr(image_view, name, value)
    monkeypatch.setattr(image_view.near_dup_repo, 'photo_groups', r.photo_groups)
    for name, value in {
        'page_rows': r.page_rows, 'count_photos': count, 'photo_totals': totals,
        'analyser_names': names, 'locate_photo': locate, 'pin_image_ids': wire_id,
    }.items():  # fmt: skip
        monkeypatch.setattr(photo_reads, name, value)
    return r


def _q(**view: Any) -> ImageQuery:
    return ImageQuery(item_filter=ItemFilter(), view=ImageViewParams(**view), limit=2)


@pytest.mark.asyncio
async def test_the_default_sort_walks_the_insert_order_newest_first(reads: Reads) -> None:
    reads.rows['v'] = [_row(9), _row(8), _row(7)]
    reads.total = Total.exact(3)
    got = await image_view.image_page(SESSION, _q(), 'store')
    segment, limit = reads.segments[0]
    assert (segment.kind, segment.order_sql, limit) == ('photos', 'p.photo_key DESC', 3)
    assert [c.image_id for c in got.items] == [uuid.UUID(int=9).hex, uuid.UUID(int=8).hex]
    assert got.next_cursor is not None
    assert (got.total, got.total_capped, got.total_unknown) == (3, False, False)
    assert got.sort_applied == 'indexed_at:desc'


@pytest.mark.asyncio
async def test_the_unlabeled_count_sorts_are_always_offered(reads: Reads) -> None:
    got = await image_view.image_page(SESSION, _q(), 'store')
    ids = [o['id'] for o in got.sort_options]
    assert {'unlabeled_count:desc', 'unlabeled_count:asc'} <= set(ids)
    reads.rows['v'] = [_row(1)]
    await image_view.image_page(SESSION, _q(sort='unlabeled_count:asc'), 'store')
    assert reads.segments[-1][0].kind == 'counts'


@pytest.mark.asyncio
async def test_an_unknown_sort_is_refused(reads: Reads) -> None:
    with pytest.raises(ImageQueryError, match='sort must be one of'):
        await image_view.image_page(SESSION, _q(sort='bogus'), 'store')


@pytest.mark.asyncio
async def test_the_near_dup_view_is_a_photo_conjunct_on_the_current_image_run(
    reads: Reads,
) -> None:
    await image_view.image_page(SESSION, _q(near_dup='member'), 'store')
    (clause,) = [c for c in reads.filters[-1].photo if 'near_dup_members' in c]
    assert clause == near_dups.view_clause('member', key='p.photo_key', project='p.project_id')
    assert "r.level = 'image' AND r.status = 'current'" in clause
    assert 'NOT m.is_representative' in clause


@pytest.mark.asyncio
async def test_a_page_of_cards_reads_the_near_duplicate_groups_once_for_the_whole_page(
    reads: Reads,
) -> None:
    reads.rows['v'] = [_row(9), _row(8)]
    lineage = uuid.UUID(int=500)
    reads.groups = {
        9: {'dedup': PhotoGroup(lineage, 4, True)},
        8: {'leak': PhotoGroup(uuid.UUID(int=501), 2, False)},
    }
    got = await image_view.image_page(SESSION, _q(), 'store')
    assert reads.group_reads == [[8, 9]]
    first, second = got.items
    assert first.near_dup == ImageNearDup(
        group_id=str(lineage), purpose='dedup', size=4, is_representative=True
    )
    assert second.near_dup == ImageNearDup(group_id=str(uuid.UUID(int=501)), purpose='leak')


@pytest.mark.asyncio
async def test_a_dedup_group_wins_over_a_leak_group_and_a_photo_in_none_serves_null(
    reads: Reads,
) -> None:
    reads.rows['v'] = [_row(9), _row(8)]
    reads.groups = {
        9: {
            'leak': PhotoGroup(uuid.UUID(int=501), 2, False),
            'dedup': PhotoGroup(uuid.UUID(int=500), 3, False),
        }
    }
    got = await image_view.image_page(SESSION, _q(), 'store')
    assert got.items[0].near_dup is not None
    assert got.items[0].near_dup.purpose == 'dedup'
    assert got.items[1].near_dup is None


@pytest.mark.asyncio
async def test_the_capture_sort_reads_the_missing_segment_when_the_present_one_is_short(
    reads: Reads,
) -> None:
    reads.rows['v'] = [_row(1, k0=NOW.replace(tzinfo=None))]
    reads.rows['n'] = [_row(2, k0=None), _row(3, k0=None)]
    got = await image_view.image_page(SESSION, _q(sort='taken_at:desc'), 'store')
    assert [(s.seg, lim) for s, lim in reads.segments] == [('v', 3), ('n', 2)]
    assert 'c.taken_local IS NULL' in reads.segments[1][0].keyset_sql
    assert len(got.items) == 2


@pytest.mark.asyncio
async def test_a_cursor_carries_the_counts_so_a_later_page_counts_nothing(reads: Reads) -> None:
    reads.rows['v'] = [_row(9), _row(8), _row(7)]
    reads.total = Total.of_count(10_001, 10_000)
    first = await image_view.image_page(SESSION, _q(source='cam'), 'store')
    assert (first.total, first.total_capped) == (10_000, True)
    before = reads.counted
    later = ImageQuery(
        item_filter=ItemFilter(),
        view=ImageViewParams(source='cam'),
        cursor=first.next_cursor,
        limit=2,
    )
    got = await image_view.image_page(SESSION, later, 'store')
    assert reads.counted == before
    assert (got.total, got.total_capped) == (10_000, True)
    assert first.next_cursor is not None
    state = decode_cursor_state(first.next_cursor, image_view._SORTS['indexed_at:desc'].spec)
    assert reads.segments[-1][0].keyset_params == {'ks0': state.after[0]}


@pytest.mark.asyncio
async def test_a_foreign_cursor_is_refused(reads: Reads) -> None:
    reads.rows['v'] = [_row(9), _row(8), _row(7)]
    first = await image_view.image_page(SESSION, _q(), 'store')
    other = ImageQuery(
        item_filter=ItemFilter(),
        view=ImageViewParams(sort='file_name:asc'),
        cursor=first.next_cursor,
    )
    with pytest.raises(CursorError):
        await image_view.image_page(SESSION, other, 'store')


@pytest.mark.asyncio
async def test_the_photo_parameters_reach_the_statement(reads: Reads) -> None:
    reads.rows['v'] = [_row(1)]
    await image_view.image_page(
        SESSION,
        _q(source='cam', label_state='all_labeled', in_holdout=True),
        'store',
    )
    flt = reads.filters[-1]
    assert 'p.source = :view_source' in flt.photo
    assert flt.params['view_source'] == 'cam'
    assert list(flt.counts) == ['pc.items > 0 AND pc.unlabeled = 0', 'pc.in_holdout > 0']


@pytest.mark.asyncio
async def test_an_empty_page_says_why(reads: Reads) -> None:
    plain = await image_view.image_page(SESSION, _q(), 'store')
    assert plain.empty_reason == 'no_images'
    narrowed = await image_view.image_page(SESSION, _q(source='x'), 'store')
    assert narrowed.empty_reason == 'no_match'
    assert narrowed.empty_message


def test_the_page_model_has_no_join_note_and_says_capped_totals() -> None:
    fields = set(ImagePage.model_fields)
    assert 'join_truncated' not in fields
    assert {'total_capped', 'total_unknown'} <= fields


@pytest.mark.asyncio
async def test_locate_serves_position_cursors_and_the_previous_image(reads: Reads) -> None:
    own = _row(5)
    reads.located = PhotoLocation(True, own, Total.exact(3), _row(6))
    reads.total = Total.exact(9)
    got = await image_view.locate_image(
        SESSION,
        _q(),
        'store',
        uuid.UUID(int=5).hex,
    )
    assert (got.in_view, got.index, got.total, got.reason) == (True, 3, 9, None)
    assert got.previous_image_id == f'{6:032x}'
    assert got.cursor_before
    assert got.cursor_after


@pytest.mark.asyncio
async def test_locate_names_why_an_image_is_absent(reads: Reads) -> None:
    gone = await image_view.locate_image(SESSION, _q(), 'store', 'not-an-id')
    assert gone.reason == 'not_found'
    reads.located = PhotoLocation(exists=False)
    assert (
        await image_view.locate_image(SESSION, _q(), 'store', uuid.UUID(int=1).hex)
    ).reason == 'not_found'
    reads.located = PhotoLocation(exists=True)
    out = await image_view.locate_image(SESSION, _q(), 'store', uuid.UUID(int=1).hex)
    assert (out.in_view, out.index, out.reason) == (False, None, 'filtered_out')


def test_carried_counts_are_the_first_pages() -> None:
    assert CarriedCounts(Total.exact(1), HiddenResult(0, 0, capped=False)).as_carry()['total'] == 1


# --- the routes ---------------------------------------------------------------------------------


@pytest.fixture
def script() -> ScriptedImages:
    return ScriptedImages()


@pytest.fixture
def client(monkeypatch: pytest.MonkeyPatch, script: ScriptedImages) -> TestClient:
    return images_client(monkeypatch, script)


def test_the_gallery_route_serves_the_capped_total_and_no_join_note(
    client: TestClient, script: ScriptedImages
) -> None:
    script.page = page([card(1)], total=10_000, total_capped=True)
    body = client.get(f'{BASE}/images', params={'limit': 5, 'sort': 'unlabeled_count:desc'}).json()
    assert (body['total'], body['total_capped'], body['total_unknown']) == (10_000, True, False)
    assert 'join_truncated' not in body
    q = script.page_calls[0]
    assert (q.limit, q.view.sort_id) == (5, 'unlabeled_count:desc')


@pytest.mark.parametrize(
    'error', [ImageQueryError('bad sort'), FilterNotMovedError('clusters', ('cluster_uids',))]
)
def test_a_refused_query_is_a_400(
    client: TestClient, script: ScriptedImages, error: Exception
) -> None:
    script.page = error
    assert client.get(f'{BASE}/images').status_code == 400


def test_a_foreign_cursor_is_a_400_cursor_invalid(
    client: TestClient, script: ScriptedImages
) -> None:
    script.page = CursorError('cursor belongs to a different sort')
    r = client.get(f'{BASE}/images', params={'cursor': 'x'})
    assert (r.status_code, r.json()['detail']['error']) == (400, 'cursor_invalid')


def test_the_locate_route_serves_the_capped_flags(
    client: TestClient, script: ScriptedImages
) -> None:
    script.location = located(4, index=10_000, index_capped=True, total=10_000, total_capped=True)
    got = client.get(f'{BASE}/images/locate', params={'target_image_id': f'{4:032x}'}).json()
    assert (got['index_capped'], got['total_capped']) == (True, True)
    assert script.locate_calls[0][1] == f'{4:032x}'


def test_the_image_table_sorts_by_unlabeled_and_serves_the_totals(
    client: TestClient, script: ScriptedImages
) -> None:
    script.page = page([card(1), card(2)], total=10_000, total_capped=True)
    got = client.get(
        f'{BASE}/table',
        params={'rows': 'images', 'sort': 'unlabeled:desc', 'columns': 'file,unlabeled'},
    ).json()
    assert script.page_calls[0].view.sort == 'unlabeled_count:desc'
    assert got['sort_applied'] == 'unlabeled:desc'
    assert (got['total'], got['total_capped']) == (10_000, True)
    assert 'join_truncated' not in got
    assert 'unlabeled:asc' in {o['id'] for o in got['sort_options']}
    assert got['items'][0]['cells']['file']['value'] == 'IMG_0001.jpg'
    assert got['items'][0]['cells']['unlabeled']['value'] == 1


def test_the_unlabeled_column_is_always_sortable(client: TestClient) -> None:
    cols = client.get(f'{BASE}/table/columns', params={'rows': 'images'}).json()['columns']
    assert next(c for c in cols if c['id'] == 'unlabeled')['sortable'] is True


def test_the_capture_cursor_compares_a_plain_timestamp() -> None:
    """The capture time is ``timestamp``: a zone-carrying cast would stop index X13."""
    sort = image_view._SORTS['taken_at:desc']
    segment = image_view._segment(sort, [NOW.replace(tzinfo=None), 5], 'v')
    assert 'AS timestamp)' in segment.keyset_sql
    assert 'timestamptz' not in segment.keyset_sql
