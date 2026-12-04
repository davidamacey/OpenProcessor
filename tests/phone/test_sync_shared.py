"""The shared-album kinds of the phone feed with no database (chapter 17 INTERFACE section 8): what each mark
becomes on the wire under the share's details choice, the snapshot, the stream's paging and the media gate.

The same rules on a real PostgreSQL (the marks function across libraries, the owner's rules, row security) are
pending the wave run: ``tests/db/test_phone_shared_plans.py`` holds the plans of the statements.
"""

from __future__ import annotations

import asyncio
import datetime as dt
import uuid
from types import SimpleNamespace
from typing import Any

import pytest

from src.core.exceptions import RequestRejectedError
from src.db.repos import library_albums, phone_sync
from src.db.repos.share_directory import AlbumShareRecord, SharedWithPerson
from src.db.repos.share_reads import TileRow
from src.domain.wire_ids import to_wire
from src.services.phone import acks, feed, shared
from src.services.sharing import credentials


PROJECT = uuid.UUID(int=7)
SHARE = uuid.UUID('0d7f4b9a-6c3e-4a1b-9e58-2b6a8c1d4f70')
ALBUM_WIRE = uuid.UUID(int=99)
PHOTO_WIRE = uuid.UUID(int=5)
TAKEN = dt.datetime(2019, 6, 14, 18, 22, 5, tzinfo=dt.UTC)


def _share(details: str = 'keep', *, download: bool = True, key: int = 3) -> SharedWithPerson:
    return SharedWithPerson(
        AlbumShareRecord(key, SHARE, PROJECT, 'ana', 44, details, download, True), 'viewer'
    )


def _mark(kind: int, key1: int = 44, key2: int = 0, *, deleted: bool = False, xid: int = 10) -> Any:
    return phone_sync.SharedMark(
        kind,
        key1,
        key2,
        ALBUM_WIRE,
        PHOTO_WIRE if kind == 3 else None,
        deleted,
        xid,
        PROJECT,
    )


def _album_row(*, visible: bool = True) -> library_albums.AlbumRow:
    return library_albums.AlbumRow(
        44,
        str(ALBUM_WIRE),
        'Trip',
        None,
        'taken_asc',
        4,
        1,
        not visible,
        'active',
        None,
        'c' * 32,
        'k',
    )


def _tile() -> TileRow:
    return TileRow(5, PHOTO_WIRE, 'k', 400, 300, TAKEN, 'Lisbon', None, None, False, False)


def _facts(details: str, **change: Any) -> shared.MemberFacts:
    level = {'keep': 'full', 'coarse': 'town'}.get(details, 'none')
    base: dict[str, Any] = {
        'held': {(44, 5): phone_sync.Member(44, 5, 3.0)},
        'album_shown': True,
        'kept': frozenset({5}),
        'tiles': {5: _tile()},
        'looks': {
            5: SimpleNamespace(aspect=1.5, thumbhash='th', taken_local='2019-06-14T18:22:05')
        },
        'taken_utc': {5: '2019-06-14T17:22:05Z'},
        'file_names': {5: 'IMG_1.jpg'},
        'level': level,
    }
    return shared.MemberFacts(**{**base, **change})


# --- the feed kinds and their checkpoints --------------------------------------------------------------


def test_the_shared_kinds_have_the_checkpoint_positions_four_and_five() -> None:
    assert acks.kind_number('shared_album.v1') == 4
    assert acks.kind_number('shared_album_member.v1') == 5
    ack = acks.parse_ack('shared_album_member.v1:7330222:44:1882')
    assert ack.position == (7330222, 44, 1882)
    assert acks.NAMES[4] == 'shared_album.v1'


def test_a_shared_kind_asked_with_no_person_is_refused_before_any_read() -> None:
    from src.schemas.curation.phone import SyncStreamRequest

    body = SyncStreamRequest(device_id=str(uuid.uuid4()), kinds=['shared_album.v1'])
    with pytest.raises(RequestRejectedError) as refused:
        asyncio.run(feed.open_stream(PROJECT, body, None, None))
    assert refused.value.status_code == 401


# --- the snapshot ----------------------------------------------------------------------------------------


def test_the_snapshot_names_every_readable_share_once_and_has_no_ack() -> None:
    other = SharedWithPerson(_share(key=4).share._replace(share_id=uuid.UUID(int=1)), 'viewer')
    line = shared.snapshot_line({(PROJECT, 44): _share(), (PROJECT, 45): other})
    assert line.type == 'shared_album.set.v1'
    assert line.data.share_ids == [str(uuid.UUID(int=1)), str(SHARE)]
    assert 'ack' not in line.model_dump()


def test_no_readable_share_is_an_empty_snapshot() -> None:
    assert shared.snapshot_line({}).data.share_ids == []


# --- an album mark ------------------------------------------------------------------------------------------


def test_a_shown_album_is_a_row_with_the_shares_choices() -> None:
    updated = dt.datetime(2026, 11, 30, 9, 14, 2, tzinfo=dt.UTC)
    line = shared.decide_album(
        'shared_album.v1:50:0:0',
        _share('coarse', download=False),
        _mark(2),
        _album_row(),
        3,
        updated,
        'Ana',
    )
    assert line.type == 'shared_album.v1'
    assert line.ack == 'shared_album.v1:50:0:0'
    data = line.data
    assert (data.share_id, data.album_id, data.name, data.count) == (
        str(SHARE),
        str(ALBUM_WIRE),
        'Trip',
        3,
    )
    assert (data.details, data.allow_download, data.shared_by) == ('coarse', False, 'Ana')
    assert data.sort == 'taken_asc'
    assert data.updated == '2026-11-30T09:14:02Z'


@pytest.mark.parametrize(
    ('mark', 'row'),
    [
        (_mark(2, deleted=True), _album_row()),
        (_mark(2), None),
        (_mark(2), _album_row(visible=False)),
    ],
)
def test_a_gone_hidden_or_unshown_album_is_a_delete_line(mark: Any, row: Any) -> None:
    line = shared.decide_album('shared_album.v1:50:0:0', _share(), mark, row, 0, None, None)
    assert line.type == 'shared_album.delete.v1'
    assert line.data.model_dump() == {'share_id': str(SHARE), 'album_id': str(ALBUM_WIRE)}


# --- a member mark under each details choice -----------------------------------------------------------------


def _member(details: str, **change: Any) -> Any:
    return shared.decide_member(
        'shared_album_member.v1:50:0:0', _share(details), _mark(3, 44, 5), _facts(details, **change)
    )


def test_keep_serves_date_place_and_file_name() -> None:
    row = _member('keep').data
    assert (row.taken_local, row.taken_utc) == ('2019-06-14T18:22:05', '2019-06-14T17:22:05Z')
    assert (row.place, row.file_name) == ('Lisbon', 'IMG_1.jpg')
    assert (row.aspect, row.thumbhash, row.position) == (1.5, 'th', 3.0)
    assert row.alt == 'Photo of June 14, 2019 at 6:22:05 PM in Lisbon'


def test_coarse_serves_the_town_but_no_file_name() -> None:
    row = _member('coarse').data
    assert row.place == 'Lisbon'
    assert row.file_name is None
    assert row.taken_local is not None


def test_drop_serves_the_date_but_no_place_and_no_file_name() -> None:
    row = _member('drop').data
    assert row.taken_local is not None
    assert (row.place, row.file_name) == (None, None)
    assert 'Lisbon' not in row.alt


def test_strip_serves_no_date_no_place_no_file_name_and_a_plain_alt() -> None:
    row = _member('strip').data
    assert (row.taken_local, row.taken_utc, row.place, row.file_name) == (None, None, None, None)
    assert row.alt == 'Photo'


def test_a_member_row_carries_no_favourite_pick_note_or_text() -> None:
    fields = set(_member('keep').data.model_dump())
    assert fields == {
        'share_id', 'album_id', 'image_id', 'position', 'aspect', 'thumbhash',
        'taken_local', 'taken_utc', 'place', 'file_name', 'alt',
    }  # fmt: skip


@pytest.mark.parametrize(
    'change',
    [
        {
            'kept': frozenset()
        },  # the owner hid, archived, trashed or blocked it: not in where_shared
        {'held': {}},  # taken out of the album
        {'album_shown': False},  # the album is hidden or gone
        {'tiles': {}},
    ],
)
def test_a_photo_the_share_no_longer_lets_out_is_a_delete_line(change: dict[str, Any]) -> None:
    line = _member('keep', **change)
    assert line.type == 'shared_album_member.delete.v1'
    assert line.data.model_dump() == {
        'share_id': str(SHARE),
        'album_id': str(ALBUM_WIRE),
        'image_id': to_wire(PHOTO_WIRE),
    }


def test_a_deleted_member_mark_is_a_delete_line_whatever_the_facts_say() -> None:
    line = shared.decide_member(
        'shared_album_member.v1:50:0:0', _share(), _mark(3, 44, 5, deleted=True), _facts('keep')
    )
    assert line.type == 'shared_album_member.delete.v1'


# --- a page ---------------------------------------------------------------------------------------------------


def test_an_unreadable_share_turns_every_mark_into_a_delete_line(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class _Refused:
        async def __aenter__(self) -> None:
            raise RequestRejectedError(404, {'error': 'share_not_found'})

        async def __aexit__(self, *exc: object) -> None:
            return None

    monkeypatch.setattr(shared.guard, 'album_binding', lambda *a, **k: _Refused())
    marks = [_mark(2), _mark(3, 44, 5)]
    albums = asyncio.run(
        shared.page_lines(9, 'shared_album.v1', marks, {(PROJECT, 44): _share()}, 50)
    )
    members = asyncio.run(
        shared.page_lines(9, 'shared_album_member.v1', marks, {(PROJECT, 44): _share()}, 50)
    )
    assert [line.type for line in albums] == ['shared_album.delete.v1']
    assert [line.type for line in members] == ['shared_album_member.delete.v1']


def test_a_page_keeps_the_marks_of_its_kind_of_readable_albums_in_order(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async def fake(person: int, kind: str, ack: str, share: Any, marks: list[Any]) -> list[Any]:
        return [m.key2 for m in marks]

    monkeypatch.setattr(shared, '_share_lines', fake)
    marks = [_mark(3, 44, 9), _mark(2, 44, 0), _mark(3, 50, 1), _mark(3, 44, 2)]
    got: Any = asyncio.run(
        shared.page_lines(9, 'shared_album_member.v1', marks, {(PROJECT, 44): _share()}, 50)
    )
    assert got == [9, 2]  # the album mark is another kind; album 50 is not readable


# --- the stream ------------------------------------------------------------------------------------------------


def test_the_stream_sends_the_snapshot_first_pages_by_the_marks_and_acks_the_horizon(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    pages = [[_mark(2, 44, 0, xid=1), _mark(3, 44, 5, xid=2)], [_mark(3, 44, 6, xid=3)]]
    asked: list[tuple[int, int, int]] = []

    async def fake_marks(
        person: int, after: tuple[int, int, int], horizon: int, limit: int
    ) -> list[Any]:
        asked.append(after)
        return pages[len(asked) - 1]

    async def fake_page_lines(
        person: int, kind: str, marks: list[Any], readable: Any, horizon: int
    ) -> list[str]:
        return [f'{kind}:{m.sync_xid}' for m in marks]

    async def fake_readable(person: int) -> dict[Any, Any]:
        return {(PROJECT, 44): _share()}

    monkeypatch.setattr(credentials, 'shared_marks', fake_marks)
    monkeypatch.setattr(shared, 'page_lines', fake_page_lines)
    monkeypatch.setattr(shared, 'readable_shares', fake_readable)
    opened = feed.Opened(
        PROJECT,
        ('shared_album_member.v1',),
        {'shared_album_member.v1': (0, 0, 0)},
        50,
        None,
        2,
        9,
    )

    async def collect() -> list[Any]:
        return [line async for line in feed.lines(opened)]

    got = asyncio.run(collect())
    assert got[0].type == 'shared_album.set.v1'
    assert got[1:4] == [
        'shared_album_member.v1:1',
        'shared_album_member.v1:2',
        'shared_album_member.v1:3',
    ]
    assert asked == [(0, 0, 0), (2, 44, 5)]  # the second page starts after the last mark read
    assert got[-1].type == 'sync.complete.v1'
    fp = shared.fingerprint({(PROJECT, 44): _share()})
    assert got[-1].data.acks == [f'shared_album_member.v1:50:{fp}:0']


# --- backfill: a changed set of shares is read from the beginning ------------------------------------------


def _other_share() -> SharedWithPerson:
    return SharedWithPerson(_share(key=4).share._replace(share_id=uuid.UUID(int=1)), 'viewer')


def test_the_fingerprint_names_the_set_whatever_its_order_and_changes_with_it() -> None:
    one = {(PROJECT, 44): _share()}
    both = {(PROJECT, 44): _share(), (PROJECT, 45): _other_share()}
    swapped = {(PROJECT, 45): _other_share(), (PROJECT, 44): _share()}
    assert shared.fingerprint(both) == shared.fingerprint(swapped)
    assert shared.fingerprint(one) != shared.fingerprint(both)
    assert shared.fingerprint({}) > 0
    assert 0 < shared.fingerprint(both) < 2**63


def test_a_device_with_the_same_set_reads_on_from_its_horizon_and_any_other_from_the_start() -> (
    None
):
    fp = shared.fingerprint({(PROJECT, 44): _share()})
    assert shared.start_after((30, fp, 0), fp) == (30, 0, 0)
    assert shared.start_after((30, fp, 0), fp + 1) == (
        0,
        0,
        0,
    )  # a share granted or lost: a backfill
    assert shared.start_after((0, 0, 0), fp) == (0, 0, 0)  # a new device


def test_only_the_final_ack_carries_the_fingerprint_so_a_cut_backfill_is_repeated() -> None:
    assert shared.line_ack('shared_album.v1', 50) == 'shared_album.v1:50:0:0'
    assert shared.complete_ack('shared_album.v1', 50, 77) == 'shared_album.v1:50:77:0'
    done = feed.complete_line(['photo.v2', 'shared_album.v1'], 50, 77)
    assert done.data.acks == ['photo.v2:50:0:0', 'shared_album.v1:50:77:0']


def _stream_starts(
    monkeypatch: pytest.MonkeyPatch, stored: tuple[int, int, int], readable: Any
) -> list[tuple[int, int, int]]:
    asked: list[tuple[int, int, int]] = []

    async def fake_marks(
        person: int, after: tuple[int, int, int], horizon: int, limit: int
    ) -> list[Any]:
        asked.append(after)
        return []

    async def fake_readable(person: int) -> Any:
        return readable

    monkeypatch.setattr(credentials, 'shared_marks', fake_marks)
    monkeypatch.setattr(shared, 'readable_shares', fake_readable)
    opened = feed.Opened(PROJECT, ('shared_album.v1',), {'shared_album.v1': stored}, 50, None, 2, 9)

    async def collect() -> None:
        _ = [line async for line in feed.lines(opened)]

    asyncio.run(collect())
    return asked


def test_a_stream_with_a_new_share_backfills_and_one_without_reads_on(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    before = {(PROJECT, 44): _share()}
    after = {**before, (PROJECT, 45): _other_share()}
    fp = shared.fingerprint(before)
    assert _stream_starts(monkeypatch, (30, fp, 0), before) == [(30, 0, 0)]
    assert _stream_starts(monkeypatch, (30, fp, 0), after) == [(0, 0, 0)]
