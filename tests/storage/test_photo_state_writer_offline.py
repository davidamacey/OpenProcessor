"""The one writer of ``photo_state`` and its month counts (delta kind 11), read as SQL with no database.

A fake session answers the capture read, the claim read and the upsert's ``RETURNING`` of the old and new
month and visibility; the tests read the delta rows the writer sends. ``store_states`` calls it for every
photo insert, capture write and erasure of a library project, and never on a workspace.
"""

from __future__ import annotations

import asyncio
import datetime as dt
import json
import uuid
from typing import TYPE_CHECKING, Any

from _fakes import FakeResult, FakeSession, Row

from src.db.repos import photo_state, state
from src.domain.tallies import KIND_TIMELINE, UNDATED_BUCKET


if TYPE_CHECKING:
    import pytest


PROJECT = uuid.UUID('00000000-0000-4000-8000-000000000001')
MAY = dt.datetime(2019, 5, 3, 12, tzinfo=dt.UTC).replace(tzinfo=None)
JUNE = dt.datetime(2019, 6, 9, 8, tzinfo=dt.UTC).replace(tzinfo=None)
TRASHED = dt.datetime(2026, 1, 1, tzinfo=dt.UTC)


def run(coro: Any) -> Any:
    return asyncio.run(coro)


def _written(
    key: int, old: tuple[Any, ...] | None, new: tuple[Any, ...], *, text: bool | None = None
) -> Row:
    """An upsert ``RETURNING`` row: (taken_local, trashed_at, hidden, archived[, locked]) before and after
    (a photo that is not locked unless the tuple says so);
    ``text``: a new row or a changed title or caption (a new row by default); no position
    moved (the pending place work is proven against PostgreSQL in tests/library/test_places_job.py)."""
    columns = ('taken_local', 'trashed_at', 'hidden', 'archived', 'locked')
    before = tuple(old or (None, None, False, False))
    after = tuple(new)
    before, after = ((*t, False) if len(t) == len(columns) - 1 else t for t in (before, after))
    return Row(
        k=key,
        inserted=old is None,
        text=old is None if text is None else text,
        moved=False,
        **{f'o_{c}': v for c, v in zip(columns, before, strict=True)},
        **{f'n_{c}': v for c, v in zip(columns, after, strict=True)},
    )


def _store(*written: Row) -> FakeSession:
    # the lock, the capture rows, the claims, the camera clocks, the hold on the location policy, the policy,
    # then the upsert
    session = FakeSession(
        FakeResult(),
        FakeResult(),
        FakeResult(),
        FakeResult(),
        FakeResult(),
        FakeResult(),
        FakeResult(list(written)),
    )
    run(photo_state.store_photo_states(session, PROJECT, [r.k for r in written] or [1]))
    return session


def _deltas(session: FakeSession) -> list[tuple[int, dt.date, int, int]]:
    inserts = [p for s, p in session.calls if 'INSERT INTO sum_deltas' in str(s)]
    assert len(inserts) <= 1
    if not inserts:
        return []
    p = inserts[0]
    return list(zip(p['kind'], p['bucket'], p['vis'], p['n'], strict=True))


def test_a_new_photo_counts_once_in_its_month_and_an_undated_one_in_the_undated_bucket() -> None:
    session = _store(
        _written(1, None, (MAY, None, False, False)),
        _written(2, None, (None,) * 2 + (False, False)),
    )
    assert sorted(_deltas(session)) == [
        (KIND_TIMELINE, UNDATED_BUCKET, 0, 1),
        (KIND_TIMELINE, dt.date(2019, 5, 1), 0, 1),
    ]


def test_a_move_of_month_or_visibility_is_minus_the_old_key_plus_the_new_one() -> None:
    session = _store(
        _written(1, (MAY, None, False, False), (JUNE, None, False, False)),
        _written(2, (MAY, None, False, False), (MAY, TRASHED, True, False)),
    )
    assert sorted(_deltas(session)) == [
        (KIND_TIMELINE, dt.date(2019, 5, 1), 0, -2),
        (KIND_TIMELINE, dt.date(2019, 5, 1), 3, 1),  # trashed beats hidden
        (KIND_TIMELINE, dt.date(2019, 6, 1), 0, 1),
    ]


def test_a_photo_moved_into_the_locked_folder_is_counted_apart_and_back_again() -> None:
    into = _store(_written(1, (MAY, None, False, False), (MAY, None, True, False, True)))
    assert sorted(_deltas(into)) == [
        (KIND_TIMELINE, dt.date(2019, 5, 1), 0, -1),
        (KIND_TIMELINE, dt.date(2019, 5, 1), 4, 1),
    ]
    out = _store(_written(1, (MAY, None, True, False, True), (MAY, None, False, False)))
    assert sorted(_deltas(out)) == [
        (KIND_TIMELINE, dt.date(2019, 5, 1), 0, 1),
        (KIND_TIMELINE, dt.date(2019, 5, 1), 4, -1),
    ]
    upsert = next(str(s) for s, _p in into.calls if 'INSERT INTO photo_state' in str(s))
    assert 'new.locked AS n_locked' in upsert


def test_a_change_that_keeps_month_and_visibility_or_no_change_inserts_no_delta() -> None:
    same = _store(_written(1, (MAY, None, False, False), (MAY.replace(day=20), None, False, False)))
    assert _deltas(same) == []
    nothing = _store()
    assert _deltas(nothing) == []


def test_the_writer_locks_its_photos_before_it_reads_anything() -> None:
    session = _store(
        _written(2, None, (MAY, None, False, False)), _written(1, None, (MAY, None, False, False))
    )
    assert session.sql(0).endswith('FOR NO KEY UPDATE')
    assert 'ORDER BY photos.photo_key' in session.sql(0)
    assert 'photo_capture' in session.sql(1)
    assert 'camera_clocks' in session.sql(3), (
        'the writer reads the library clocks once, after the claims'
    )


def test_the_upsert_compares_with_is_distinct_from_and_returns_old_and_new_under_aliases() -> None:
    session = _store(_written(1, None, (MAY, None, False, False)))
    upsert = next(str(s) for s, _p in session.calls if 'INSERT INTO photo_state' in str(s))
    assert 'IS DISTINCT FROM' in upsert
    assert 'old.trashed_at AS o_trashed_at' in upsert
    assert 'new.taken_local AS n_taken_local' in upsert
    assert 'updated_at' not in upsert.split('WHERE')[-1].split('RETURNING')[0]


def test_a_new_photo_or_a_changed_title_or_caption_refreshes_the_search_copy_at_once() -> None:
    session = _store(
        _written(1, None, (MAY, None, False, False)),
        _written(2, (MAY, None, False, False), (MAY, None, True, False)),
        _written(3, (MAY, None, False, False), (MAY, None, False, False), text=True),
    )
    upsert = next(str(s) for s, _p in session.calls if 'INSERT INTO photo_state' in str(s))
    assert 'old.title IS DISTINCT FROM new.title' in upsert
    assert 'old.caption IS DISTINCT FROM new.caption' in upsert
    refreshes = [p for s, p in session.calls if 'INSERT INTO photo_search' in str(s)]
    assert refreshes == [{'keys': [1, 3]}]
    hidden_only = _store(_written(2, (MAY, None, False, False), (MAY, None, True, False)))
    assert not [s for s, _p in hidden_only.calls if 'photo_search' in str(s)]


def test_delete_reverses_the_counts_of_the_rows_it_removes() -> None:
    session = FakeSession(
        FakeResult(
            [
                Row(
                    o_taken_local=MAY,
                    o_trashed_at=None,
                    o_hidden=False,
                    o_archived=True,
                    o_locked=False,
                ),
                Row(
                    o_taken_local=None,
                    o_trashed_at=None,
                    o_hidden=False,
                    o_archived=False,
                    o_locked=False,
                ),
            ]
        )
    )
    assert run(photo_state.delete_photo_states(session, PROJECT, [2, 1, 2])) == 2
    assert 'DELETE FROM photo_state' in session.sql(0)
    assert sorted(_deltas(session)) == [
        (KIND_TIMELINE, UNDATED_BUCKET, 0, -1),
        (KIND_TIMELINE, dt.date(2019, 5, 1), 1, -1),
    ]
    assert run(photo_state.delete_photo_states(FakeSession(), PROJECT, [])) == 0


class Hook:
    def __init__(self, monkeypatch: pytest.MonkeyPatch, *, library: bool) -> None:
        self.calls: list[tuple[str, list[int]]] = []
        self.library = library

        async def is_library(_s: Any, _p: Any) -> bool:
            self.calls.append(('is_library', []))
            return self.library

        async def store(_s: Any, _p: Any, keys: Any) -> int:
            self.calls.append(('store', list(keys)))
            return 0

        async def delete(_s: Any, _p: Any, keys: Any) -> int:
            self.calls.append(('delete', list(keys)))
            return 0

        async def captures(*_a: Any, **_k: Any) -> list[Any]:
            self.calls.append(('capture', []))
            return []

        async def delete_captures(*_a: Any) -> dict[int, bool]:
            self.calls.append(('delete_captures', []))
            return {}

        async def items(*_a: Any, **_k: Any) -> tuple[list[Any], list[Any]]:
            return [], []

        async def zero(*_a: Any) -> None:
            return None

        async def lock(_s: Any, keys: Any) -> list[int]:
            self.calls.append(('lock', list(keys)))
            return list(keys)

        for name, fn in {
            'lock_photos': lock,
            'is_library': is_library,
            'store_photo_states': store,
            'delete_photo_states': delete,
            '_store_capture': captures,
            '_delete_captures': delete_captures,
            '_delete_items': items,
            '_add_zero_counts': zero,
        }.items():
            monkeypatch.setattr(state, name, fn)
        monkeypatch.setattr(state, 'tally_context', _empty_context)
        monkeypatch.setattr(state.settings_repo, 'location_policy_for_write', _stored_in_full)
        monkeypatch.setattr(state.tallies, 'tally_deltas', lambda *_a: [])


async def _empty_context(*_a: Any) -> Any:
    return None


async def _stored_in_full(*_a: Any) -> str:
    return 'store'


def _store_states(**kwargs: Any) -> None:
    run(state.store_states(FakeSession(), PROJECT, **kwargs))


def test_the_hook_writes_the_rows_of_new_photos_and_of_captures_on_a_library(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    hook = Hook(monkeypatch, library=True)
    _store_states(
        photos_added=[3, 1], capture=[{'photo_key': 3, 'lat': None}, {'photo_key': 7, 'lat': None}]
    )
    assert ('store', [1, 3, 7]) in hook.calls
    assert hook.calls.index(('lock', [3, 7])) < hook.calls.index(('capture', []))
    assert hook.calls.index(('capture', [])) < hook.calls.index(('store', [1, 3, 7]))


def test_the_hook_deletes_the_rows_before_the_captures_go(monkeypatch: pytest.MonkeyPatch) -> None:
    hook = Hook(monkeypatch, library=True)
    _store_states(delete_photos=[4, 2])
    assert hook.calls.index(('delete', [4, 2])) < hook.calls.index(('delete_captures', []))
    assert not [c for c in hook.calls if c[0] == 'store']


def test_the_hook_writes_nothing_on_a_workspace_and_reads_nothing_for_an_item_write(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    hook = Hook(monkeypatch, library=False)
    _store_states(photos_added=[1], capture=[{'photo_key': 1, 'lat': None}], delete_photos=[2])
    assert not [c for c in hook.calls if c[0] in ('store', 'delete')]
    hook.calls.clear()
    _store_states(delete_items=[5])
    assert ('is_library', []) not in hook.calls


def test_is_library_is_one_read_of_the_project_kind() -> None:
    session = FakeSession(FakeResult(['library']))
    assert run(photo_state.is_library(session, PROJECT)) is True
    assert 'SELECT projects.kind' in session.sql()
    assert run(photo_state.is_library(FakeSession(FakeResult(['workspace'])), PROJECT)) is False


def _photo_row(key: int, media_kind: str) -> Row:
    """What the writer's read of ``photos`` (left-joined to ``photo_capture``) returns for one photo."""
    return Row(
        photo_key=key,
        source_identifier='clip.mp4',
        width=1920,
        height=1080,
        media_kind=media_kind,
        camera_make=None,
        camera_model=None,
        software=None,
        camera_serial=None,
        taken_local=None,
        taken_utc=None,
        offset_minutes=None,
        time_source=None,
        lat=None,
        lon=None,
        title=None,
        caption=None,
    )


def test_the_writers_input_reads_the_media_kind_of_the_photo_and_a_rebuild_keeps_it() -> None:
    """A video is a ``photos`` row with ``media_kind = 'video'``; the one writer reads it with the file facts
    and writes it into ``photo_state``, so refolding every photo (a rebuild) leaves it as it was."""
    for kind in ('video', 'photo'):
        session = FakeSession(
            FakeResult(),
            FakeResult([_photo_row(1, kind)]),
            FakeResult(),
            FakeResult(),
            FakeResult(),
            FakeResult(),
            FakeResult([_written(1, None, (None, None, False, False))]),
        )
        run(photo_state.store_photo_states(session, PROJECT, [1]))
        assert 'photos.media_kind' in session.sql(1)
        upsert, params = next(c for c in session.calls if 'INSERT INTO photo_state' in str(c[0]))
        assert 'media_kind' in str(upsert)
        assert [row['media_kind'] for row in json.loads(params['rows'])] == [kind]
