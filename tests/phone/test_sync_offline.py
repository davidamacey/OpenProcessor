"""The phone feed's decisions with no database: the view rule's statement, the ack parser and the
decision each mark becomes on the wire.

The same rules on a real PostgreSQL are in ``tests/phone/test_sync_feed.py`` and
``tests/phone/test_sync_view_rules.py`` (pending the wave run).
"""

from __future__ import annotations

import asyncio
import uuid
from typing import Any

from src.db.queries.library_filter.objects import LibraryScope
from src.domain.library_visibility import ARCHIVED, SHOWN, VISIBILITY_SQL, ActiveRule
from src.services.phone import view
from tests._fake_args import fake_session


PROJECT = uuid.UUID(int=3)
PERSON = ActiveRule(1, 'person', 'hide', {'entity_key': 7}, person_key=7)
LESS = ActiveRule(2, 'class', 'show_less', {'class_name': 'car'})


class _Result:
    def __init__(self, keys: list[int]) -> None:
        self._keys = keys

    def scalars(self) -> list[int]:
        return self._keys


class _Session:
    """Answers every statement with ``keys`` and keeps what it was asked."""

    def __init__(self, keys: list[int]) -> None:
        self.keys = keys
        self.asked: list[tuple[str, dict[str, Any]]] = []

    async def execute(self, statement: Any, params: dict[str, Any]) -> _Result:
        self.asked.append((str(statement), params))
        return _Result(self.keys)


def _scope(*rules: ActiveRule) -> LibraryScope:
    return LibraryScope(project_id=PROJECT, location_policy='store', exclusion_rules=rules)


# --- the view rule (INTERFACE section 6) -------------------------------------------------------------


def test_with_no_rule_the_view_is_the_visibility_test_alone() -> None:
    where, params = view.phone_where(_scope())
    assert where == [f'{VISIBILITY_SQL} IN ({SHOWN}, {ARCHIVED})']
    assert params == {}


def test_a_hide_rule_adds_the_view_clauses_and_a_show_less_rule_adds_none() -> None:
    where, params = view.phone_where(_scope(PERSON, LESS))
    assert where[0] == f'{VISIBILITY_SQL} IN ({SHOWN}, {ARCHIVED})'
    assert len(where) == 2
    assert where[1].startswith('NOT (')
    assert 'analysis_ledger' in where[1]  # a person rule fails closed on unprocessed photos
    assert params
    assert all(name.startswith(view.PHONE_VIEW_PREFIX) for name in params)
    assert view.phone_where(_scope(LESS))[0] == where[:1]


def test_the_keys_are_read_in_one_statement_by_the_primary_key() -> None:
    session = _Session([5, 3])
    kept = asyncio.run(view.phone_view_keys(fake_session(session), _scope(PERSON), [3, 5, 9, 3]))
    assert kept == {3, 5}
    ((sql, params),) = session.asked
    assert 's.photo_key = ANY(CAST(:keys AS bigint[]))' in sql
    assert f'{VISIBILITY_SQL} IN ({SHOWN}, {ARCHIVED})' in sql
    assert params['keys'] == [3, 5, 9]


def test_no_keys_reads_nothing() -> None:
    session = _Session([1])
    assert asyncio.run(view.phone_view_keys(fake_session(session), _scope(), [])) == set()
    assert session.asked == []


# --- the ack parser (INTERFACE section 5 item 3) ----------------------------------------------------


def test_an_ack_reads_back_as_the_kind_and_position_it_was_written_from() -> None:
    from src.services.phone import acks

    text = acks.format_ack('photo.v2', (7330213, 1882, 0))
    assert text == 'photo.v2:7330213:1882:0'
    assert acks.parse_ack(text) == acks.Ack('photo.v2', (7330213, 1882, 0))


def test_a_malformed_or_out_of_range_ack_is_refused() -> None:
    import pytest

    from src.services.phone import acks

    for bad in ('photo.v2:1:2', 'photo:1:2:3', 'photo.v2:-1:2:3', f'photo.v2:1:{2**63}:0'):
        with pytest.raises(acks.AckError):
            acks.parse_ack(bad)


def test_an_unknown_kind_or_version_is_422_sync_type_unknown() -> None:
    import pytest

    from src.core.exceptions import RequestRejectedError
    from src.services.phone import acks

    for kind in ('photo.v1', 'person.v1'):
        with pytest.raises(RequestRejectedError) as caught:
            acks.kind_number(kind)
        assert caught.value.status_code == 422
        assert caught.value.detail['error'] == 'sync_type_unknown'
    assert [acks.kind_number(k) for k in ('photo.v2', 'album.v1', 'album_member.v1')] == [1, 2, 3]


def test_the_last_ack_of_each_kind_is_the_furthest_position_whatever_the_order() -> None:
    from src.services.phone import acks

    sent = [
        acks.parse_ack('photo.v2:9:1:0'),
        acks.parse_ack('album.v1:4:2:0'),
        acks.parse_ack('photo.v2:9:0:0'),
        acks.parse_ack('photo.v2:8:99:0'),
    ]
    assert acks.latest(sent) == {'photo.v2': (9, 1, 0), 'album.v1': (4, 2, 0)}


# --- the decision of each mark (INTERFACE section 5 items 4 and 5) -----------------------------------

IMAGE = uuid.UUID(int=0xA1)
ALBUM_ID = uuid.UUID(int=0xB2)


def _mark(kind: int, key1: int, key2: int = 0, *, xid: int = 10, deleted: bool = False) -> Any:
    from src.db.repos.phone_sync import Mark

    wire2 = uuid.UUID(int=0xC000 + key2) if kind == 3 else None
    wire1 = ALBUM_ID if kind in (2, 3) else uuid.UUID(int=0xD000 + key1)
    return Mark(kind, key1, key2, wire1, wire2, deleted, xid)


def _tile(key: int, *badges: str) -> Any:
    from src.schemas.curation.library_organise import PhotoTile

    return PhotoTile(
        image_id=uuid.UUID(int=0xD000 + key).hex,
        aspect=1.5,
        thumbhash=None,
        thumbnail_url='/t',
        taken_local='2019-06-14T18:22:05',
        favourite=True,
        pick='pick',
        badges=list(badges),
        alt='Photo of June 14, 2019',
    )


def _extras() -> Any:
    import datetime as dt

    from src.db.repos.phone_sync import PhotoExtras

    # photo_state.taken_utc is a timestamp without a zone that holds UTC
    return PhotoExtras(
        dt.datetime(2019, 6, 14, 17, 22, 5, tzinfo=dt.UTC).replace(tzinfo=None),
        dt.datetime(2026, 11, 30, 9, 14, 2, tzinfo=dt.UTC),
        uuid.UUID(int=0xE1),
        None,
        'gain_map',
    )


def test_the_row_serves_the_hdr_kind_the_extras_read_gave_and_null_when_not_read() -> None:
    import dataclasses

    from src.services.phone import feed

    extras = _extras()
    assert feed.photo_row(_tile(7), extras).hdr_kind == 'gain_map'
    unread = dataclasses.replace(extras, hdr_kind=None)
    assert feed.photo_row(_tile(7), unread).hdr_kind is None


def test_the_extras_statement_reads_hdr_kind_by_the_capture_primary_key() -> None:
    from src.db.repos import phone_sync

    sql = phone_sync.S2_EXTRAS
    assert 'c.hdr_kind' in sql
    assert 'LEFT JOIN photo_capture c ON c.photo_key = s.photo_key' in sql


def test_a_photo_in_view_is_its_row_with_the_tile_s_fields() -> None:
    from src.services.phone import feed

    line = feed.decide_photo('photo.v2', _mark(1, 7), {7}, {7: _tile(7, 'live')}, {7: _extras()})
    assert line.type == 'photo.v2'
    assert line.ack == 'photo.v2:10:7:0'
    row = line.data
    assert (row.favourite, row.in_timeline, row.media, row.stack_pick) == (
        True,
        True,
        'live',
        'pick',
    )
    assert row.taken_utc == '2019-06-14T17:22:05Z'
    assert row.updated == '2026-11-30T09:14:02Z'
    assert row.stack_id == uuid.UUID(int=0xE1).hex


def test_a_video_in_view_is_a_video_row_with_its_length() -> None:
    """Chapter 14 joined: the tile's ``media_kind`` and ``duration_s`` reach the row."""
    from src.services.phone import feed

    tile = _tile(8).model_copy(update={'media_kind': 'video', 'duration_s': 12.5})
    line = feed.decide_photo('photo.v2', _mark(1, 8), {8}, {8: tile}, {8: _extras()})
    assert line.type == 'photo.v2'
    assert (line.data.media, line.data.duration_s, line.data.hdr_kind) == (
        'video',
        12.5,
        'gain_map',
    )


def test_an_archived_photo_stays_on_the_phone_out_of_the_timeline() -> None:
    from src.services.phone import feed

    line = feed.decide_photo(
        'photo.v2', _mark(1, 7), {7}, {7: _tile(7, 'archived')}, {7: _extras()}
    )
    assert line.type == 'photo.v2'
    assert line.data.in_timeline is False


def test_a_photo_out_of_view_or_gone_is_a_delete_line_with_only_its_wire_id() -> None:
    from src.services.phone import feed

    tiles, extras = {7: _tile(7)}, {7: _extras()}
    for mark, kept in ((_mark(1, 7), set()), (_mark(1, 7, deleted=True), {7}), (_mark(1, 8), {8})):
        line = feed.decide_photo('photo.v2', mark, kept, tiles, extras)
        assert line.type == 'photo.delete.v2'
        assert line.data.model_dump() == {'image_id': mark.wire1.hex}
        assert line.ack == f'photo.v2:10:{mark.key1}:0'


def test_an_album_member_is_a_line_only_when_its_album_shows_and_its_photo_is_in_view() -> None:
    from src.db.repos.phone_sync import Member
    from src.services.phone import feed

    mark = _mark(3, 4, 7)
    held = {(4, 7): Member(4, 7, 3.0)}
    line = feed.decide_member('album_member.v1', mark, held, {4}, {7})
    assert line.type == 'album_member.v1'
    assert line.data.model_dump() == {
        'album_id': str(ALBUM_ID),
        'image_id': mark.wire2.hex,
        'position': 3.0,
    }
    for shown, kept, members in (({4}, set(), held), (set(), {7}, held), ({4}, {7}, {})):
        gone = feed.decide_member('album_member.v1', mark, members, shown, kept)
        assert gone.type == 'album_member.delete.v1'
        assert gone.ack == 'album_member.v1:10:4:7'


def test_an_album_a_hide_rule_names_or_that_is_hidden_is_a_delete_line() -> None:
    from src.db.repos.library_albums import AlbumRow
    from src.services.phone import feed

    row = AlbumRow(4, str(ALBUM_ID), 'Lisbon', None, None, 9, 1, False, 'active', None, None, None)
    found = feed._Albums({4: row}, frozenset(), {4: 2}, {})
    line = feed.decide_album('album.v1', _mark(2, 4), found)
    assert line.type == 'album.v1'
    assert (line.data.name, line.data.count, line.data.sort) == ('Lisbon', 2, 'position')
    named = feed._Albums({4: row}, frozenset({str(ALBUM_ID)}), {4: 2}, {})
    assert feed.decide_album('album.v1', _mark(2, 4), named).type == 'album.delete.v1'
    hidden = feed._Albums(
        {4: AlbumRow(4, str(ALBUM_ID), 'x', None, None, 9, 1, True, 'active', None, None, None)},
        frozenset(),
        {},
        {},
    )
    assert feed.decide_album('album.v1', _mark(2, 4), hidden).type == 'album.delete.v1'


# --- resets and the completion ack (INTERFACE section 5 items 2 and 4; fact 4) -----------------------


def _checkpoint(kind: int, xid: int, chain_floor: int = 0) -> Any:
    from src.db.repos.phone_sync import Checkpoint

    return Checkpoint(kind, (xid, 0, 0), chain_floor)


def test_the_reset_cases_and_a_caught_up_device_that_is_not_one() -> None:
    from src.db.repos.phone_sync import Horizon
    from src.services.phone import feed

    horizon = Horizon(500, 520)
    assert feed.reset_reason(True, [], horizon, 0) == 'requested'
    assert feed.reset_reason(False, [_checkpoint(1, 520)], horizon, 0) == 'ahead'
    assert feed.reset_reason(False, [_checkpoint(1, 99)], horizon, 100) == 'pruned'
    assert feed.reset_reason(False, [_checkpoint(9, 400)], horizon, 0) == 'kind_changed'
    # a device that completed a stream acked that stream's horizon; a later floor is at most a horizon
    assert feed.reset_reason(False, [_checkpoint(1, 400)], horizon, 400) is None
    assert feed.reset_reason(False, [], horizon, 400) is None


def test_a_checkpoint_of_a_device_that_started_over_under_the_floor_is_not_below_it() -> None:
    """A device that began from nothing after the prune acks rows whose transactions are older than the floor;
    those tombstones were gone before it began, so it missed none. Only a chain that began under a lower floor can
    have missed a pruned tombstone."""
    from src.db.repos.phone_sync import Horizon
    from src.services.phone import feed

    horizon = Horizon(500, 520)
    assert feed.reset_reason(False, [_checkpoint(1, 99, chain_floor=100)], horizon, 100) is None
    assert feed.reset_reason(False, [_checkpoint(1, 99, chain_floor=60)], horizon, 100) == 'pruned'
    assert feed.reset_reason(False, [_checkpoint(1, 99, chain_floor=0)], horizon, 100) == 'pruned'
    both = [_checkpoint(1, 99, chain_floor=100), _checkpoint(2, 99, chain_floor=60)]
    assert feed.reset_reason(False, both, horizon, 100) == 'pruned'


def test_the_complete_line_acks_every_kind_at_the_horizon() -> None:
    from src.services.phone import feed

    line = feed.complete_line(['photo.v2', 'album.v1'], 7330300)
    assert line.data.acks == ['photo.v2:7330300:0:0', 'album.v1:7330300:0:0']
    assert line.ack == 'photo.v2:7330300:0:0'
    assert line.data.horizon == '7330300'


# --- the stream: pages, no session while a line is written, cut and resumed --------------------------


class _Factory:
    """``async_session_factory()`` whose sessions count how many are open."""

    def __init__(self) -> None:
        self.open = 0

    def __call__(self) -> _Factory:
        return self

    async def __aenter__(self) -> object:
        self.open += 1
        return object()

    async def __aexit__(self, *_: object) -> None:
        self.open -= 1


def _stream(monkeypatch: Any, marks: list[Any], kept: set[int], page_size: int) -> Any:
    import contextlib

    from src.db.repos import phone_sync
    from src.services.phone import feed

    factory = _Factory()

    @contextlib.asynccontextmanager
    async def tx(_session: object, _project: object) -> Any:
        yield _session

    async def page(_s: object, _p: object, kind: int, after: Any, horizon: int, limit: int) -> Any:
        rows = sorted((m for m in marks if m.kind == kind), key=lambda m: m.position)
        return [m for m in rows if after < m.position and m.sync_xid < horizon][:limit]

    async def page_lines(_s: object, _p: object, kind: str, page_marks: Any) -> Any:
        return [
            feed.decide_photo(kind, m, kept, {m.key1: _tile(m.key1)}, {m.key1: _extras()})
            for m in page_marks
        ]

    monkeypatch.setattr(feed, 'async_session_factory', lambda: factory)
    monkeypatch.setattr(feed, 'project_tx', tx)
    monkeypatch.setattr(phone_sync, 'page', page)
    monkeypatch.setattr(feed, '_page_lines', page_lines)
    return factory


def _read(opened: Any, factory: _Factory, stop_after: int | None = None) -> list[Any]:
    from src.services.phone import feed

    async def run() -> list[Any]:
        out = []
        async for line in feed.lines(opened):
            assert factory.open == 0, 'a session is open while a line is written'
            out.append(line)
            if stop_after is not None and len(out) == stop_after:
                break
        return out

    return asyncio.run(run())


def _opened(start: tuple[int, int, int], horizon: int, page_size: int) -> Any:
    from src.services.phone import feed

    return feed.Opened(PROJECT, ('photo.v2',), {'photo.v2': start}, horizon, None, page_size)


def test_a_three_page_stream_cut_at_every_line_and_resumed_from_the_last_ack_loses_and_repeats_nothing(
    monkeypatch: Any,
) -> None:
    from src.services.phone import acks

    marks = [_mark(1, k, xid=100 + k // 3) for k in range(1, 10)]
    marks.append(_mark(1, 50, xid=900))  # a transaction at or past the horizon: not yet
    kept = {k for k in range(1, 10) if k % 4}
    factory = _stream(monkeypatch, marks, kept, page_size=3)
    whole = _read(_opened((0, 0, 0), 800, 3), factory)
    assert [line.type for line in whole][-1] == 'sync.complete.v1'
    assert len(whole) == 10
    expected = [(line.type, line.ack) for line in whole[:-1]]
    for cut in range(1, len(whole)):
        first = _read(_opened((0, 0, 0), 800, 3), factory, stop_after=cut)
        resumed_at = acks.parse_ack(first[-1].ack).position
        rest = _read(_opened(resumed_at, 800, 3), factory)
        assert [(x.type, x.ack) for x in first + rest[:-1]] == expected
    kinds = {line.type for line in whole[:-1]}
    assert kinds == {'photo.v2', 'photo.delete.v2'}


# --- the marking job's tests (INTERFACE section 5 item 7) ----------------------------------------------


def _rule_row(
    key: int, kind: str, level: str, subject: dict[str, Any], *, enabled: bool = True
) -> Any:
    return {
        'rule_key': key,
        'rule_id': uuid.uuid4(),
        'subject_kind': kind,
        'subject': subject,
        'level': level,
        'enabled': enabled,
        'entity_id': uuid.UUID(int=0xF0 + key) if kind in ('person', 'album') else None,
        'note': None,
    }


def test_a_change_keeps_the_old_version_as_json_and_only_hiding_versions_are_tested() -> None:
    import json

    from src.services.phone import marks_job

    old = _rule_row(1, 'class', 'hide', {'class_name': 'car'})
    change = marks_job.change(old['rule_id'], old)
    assert json.loads(json.dumps(change)) == change
    assert change['old']['level'] == 'hide'
    assert change['old']['rule_key'] == 1
    now = {**change, 'new': marks_job.rule_version(_rule_row(1, 'class', 'show_less', {}))}
    assert [v['level'] for _k, v in marks_job._versions([now])] == ['hide']
    off = _rule_row(2, 'text', 'hide', {'text': 'x'}, enabled=False)
    assert marks_job._versions([{**marks_job.change(off['rule_id'], off), 'new': None}]) == []


def test_an_album_rule_marks_its_album_and_a_rule_s_test_is_its_own_view_rule() -> None:
    from src.services.phone import marks_job

    row = _rule_row(3, 'album', 'hide', {'entity_key': 44})
    album = {**marks_job.change(row['rule_id'], None), 'new': marks_job.rule_version(row)}
    assert marks_job._albums([album]) == {44}
    tests, params = marks_job.rule_tests(_scope(), [PERSON])
    ((test,),) = (tests,)
    assert test.startswith('NOT (NOT (')
    assert 'analysis_ledger' in test
    assert params
    assert marks_job.rule_tests(_scope(), [LESS]) == ([], {})


def test_a_rule_write_that_cannot_queue_the_job_is_logged_not_raised(monkeypatch: Any) -> None:
    from src.core.exceptions import RequestRejectedError
    from src.services.phone import marks_job

    async def refuse(*_a: Any, **_k: Any) -> None:
        raise RequestRejectedError(503, {'error': 'queue_unavailable', 'message': 'down'})

    monkeypatch.setattr(marks_job, 'start_job', refuse)
    change = marks_job.change(uuid.uuid4(), None)
    assert (
        asyncio.run(marks_job.start_rule_marks(fake_session(object()), PROJECT, [change])) is None
    )


def test_a_stream_or_a_reset_naming_an_unknown_kind_is_the_served_422_sync_type_unknown() -> None:
    import pytest

    from src.core.exceptions import RequestRejectedError
    from src.schemas.curation.phone import SyncResetRequest, SyncStreamRequest
    from src.services.phone import acks, feed

    device = str(uuid.uuid4())
    stream = SyncStreamRequest.model_validate({'device_id': device, 'kinds': ['photo.v99']})
    reset = SyncResetRequest.model_validate({'device_id': device, 'kinds': ['photo.v99']})
    with pytest.raises(RequestRejectedError) as opened:
        asyncio.run(feed.open_stream(PROJECT, stream, None))
    with pytest.raises(RequestRejectedError) as dropped:
        asyncio.run(acks.drop_acks(PROJECT, reset, None))
    for caught in (opened, dropped):
        assert (caught.value.status_code, caught.value.detail['error']) == (
            422,
            'sync_type_unknown',
        )
