"""Capture-time, position and text edits of library photos against a real PostgreSQL (pending the wave run).

Each edit is a claim over what the file says through lane GF's act path; undo withdraws it and the
fold keeps a later edit.
"""

from __future__ import annotations

import asyncio
import datetime as dt
import uuid
from typing import Any, cast

import pytest
from _metadata_world import Shot, capture_rows, search_doc, state, world

from src.db.session import async_session_factory, project_tx
from src.services.library.metadata import edits, text, view
from src.services.record import human


pytestmark = [pytest.mark.db, pytest.mark.usefixtures('bound_async_engine')]

NOON = dt.datetime.fromisoformat('2019-06-14T12:00:00')


def _local(pg: Any, key: int) -> dt.datetime:
    value = state(pg, key)['taken_local']
    assert isinstance(value, dt.datetime)
    return value


def test_a_stale_expected_revision_is_a_conflict_and_the_right_one_writes(pg) -> None:
    async def scenario() -> Any:
        w = await world(pg, 'stale', [Shot()])
        change = edits.TimeChange(shift_minutes=60)
        await edits.edit_capture_time(w.project, w.keys, change, expected_revision=0)
        with pytest.raises(human.RevisionConflictError):
            await edits.edit_capture_time(w.project, w.keys, change, expected_revision=0)
        return w, await edits.edit_capture_time(w.project, w.keys, change, expected_revision=1)

    w, ok = asyncio.run(scenario())
    assert ok.status == 'written'
    assert _local(pg, w.keys[0]) == dt.datetime.fromisoformat('2019-06-14T20:22:05')
    assert state(pg, w.keys[0])['revision'] == 2


def test_a_batch_shift_moves_each_photo_with_its_own_offset(pg) -> None:
    shots = [Shot(offset=60), Shot(offset=-300), Shot(offset=None), Shot(offset=120)]

    async def scenario() -> Any:
        w = await world(pg, 'batch', shots)
        out = await edits.edit_capture_time(
            w.project, w.keys[:3], edits.TimeChange(shift_minutes=90)
        )
        return w, out

    w, out = asyncio.run(scenario())
    assert (out.status, out.written) == ('written', 3)
    base = dt.datetime.fromisoformat('2019-06-14T18:22:05')
    moved = base + dt.timedelta(minutes=90)
    rows = [state(pg, k) for k in w.keys]
    assert [r['taken_local'] for r in rows] == [moved, moved, moved, base]
    # local and UTC stay consistent: UTC is the wall clock minus the photo's own offset
    assert rows[0]['taken_utc'] == moved - dt.timedelta(minutes=60)
    assert rows[1]['taken_utc'] == moved + dt.timedelta(minutes=300)
    assert [r['time_source'] for r in rows[:3]] == ['user'] * 3


def test_a_shift_of_a_photo_with_an_unknown_offset_invents_none(pg) -> None:
    async def scenario() -> Any:
        w = await world(pg, 'floating', [Shot(offset=None)])
        await edits.edit_capture_time(w.project, w.keys, edits.TimeChange(shift_minutes=-1440))
        return w

    w = asyncio.run(scenario())
    row = state(pg, w.keys[0])
    assert row['taken_local'] == dt.datetime.fromisoformat('2019-06-13T18:22:05')
    assert row['taken_utc'] is None


def test_undo_keeps_a_later_edit_and_a_reread_never_overwrites_a_correction(pg) -> None:
    async def scenario() -> Any:
        w = await world(pg, 'undo', [Shot(), Shot()])
        first = await edits.edit_capture_time(w.project, w.keys, edits.TimeChange(shift_minutes=60))
        later = await edits.edit_capture_time(
            w.project, w.keys[:1], edits.TimeChange(set_taken_local=NOON)
        )
        await human.undo_gallery_operation(w.project, uuid.UUID(first.op_id or ''))
        after_undo = [_local(pg, k) for k in w.keys]
        await capture_rows(w.project, w.keys, [Shot(local='2001-01-01T00:00:00')] * 2)
        return w, later, after_undo

    w, later, after_undo = asyncio.run(scenario())
    assert later.status == 'written'
    # photo 0: the later "set" survives the undo of the shift; photo 1: back to the file's time
    assert after_undo == [NOON, dt.datetime.fromisoformat('2019-06-14T18:22:05')]
    # a re-read of the files: the correction stays, the uncorrected photo follows the new read
    assert _local(pg, w.keys[0]) == NOON
    assert _local(pg, w.keys[1]) == dt.datetime.fromisoformat('2001-01-01T00:00:00')


def test_overrides_list_live_claims_with_their_operation_and_drop_an_undone_one(pg) -> None:
    async def scenario() -> Any:
        w = await world(pg, 'overrides', [Shot()])
        shift = await edits.edit_capture_time(w.project, w.keys, edits.TimeChange(shift_minutes=5))
        titled = await text.edit_text(w.project, w.keys, title='Lisbon', caption='Day one')

        async def page() -> Any:
            with w.bound():
                async with async_session_factory()() as session:
                    return await view.read_media_metadata(session, w.project, w.ids[0])

        before = await page()
        await human.undo_gallery_operation(w.project, uuid.UUID(shift.op_id or ''))
        return shift, titled, before, await page()

    shift, titled, before, after = asyncio.run(scenario())
    assert before is not None
    assert {o.field: o.op_id for o in before.overrides} == {
        'taken_local': shift.op_id,
        'offset_minutes': shift.op_id,
        'title': titled.op_id,
        'caption': titled.op_id,
    }
    assert before.effective.time_source == 'user'
    assert before.read.time_source == 'exif_original'
    assert (before.title, before.caption) == ('Lisbon', 'Day one')
    assert after is not None
    assert sorted(o.field for o in after.overrides) == ['caption', 'title']
    assert after.effective.taken_local == after.read.taken_local


def test_a_title_change_refreshes_the_search_copy_in_the_same_transaction(pg) -> None:
    async def scenario() -> Any:
        w = await world(pg, 'search', [Shot(title='from the file')])
        before = search_doc(pg, w.keys[0])
        await text.edit_text(w.project, w.keys, title='Pastel de nata')
        return w, before

    w, before = asyncio.run(scenario())
    assert before is not None
    assert 'file' in before
    after = search_doc(pg, w.keys[0])
    assert after is not None
    assert 'pastel' in after
    assert 'file' not in after


def test_a_position_follows_the_location_policy(pg, monkeypatch) -> None:
    async def policy(name: str) -> Any:
        async def read(*, fresh: bool = False) -> tuple[str, int]:
            return name, 0

        monkeypatch.setattr(edits, 'read_location_policy', read)

    async def scenario() -> Any:
        w = await world(pg, 'place', [Shot(), Shot(), Shot()])
        await policy('store_coarse')
        await edits.edit_location(
            w.project, w.keys[:1], lat=38.72234, lon=-9.13931, altitude_m=12.0
        )
        await policy('store')
        await edits.edit_location(w.project, w.keys[1:2], lat=38.72234, lon=-9.13931)
        await policy('drop')
        with pytest.raises(Exception, match='keeps no positions'):
            await edits.edit_location(w.project, w.keys[2:], lat=1.0, lon=2.0)
        return w

    w = asyncio.run(scenario())
    coarse, exact, dropped = (state(pg, k) for k in w.keys)
    assert (coarse['lat'], coarse['lon'], coarse['location_source']) == (38.72, -9.14, 'user')
    assert (exact['lat'], exact['lon']) == (38.72234, -9.13931)
    assert dropped['lat'] is None


def test_another_projects_photo_is_missing_not_edited(pg) -> None:
    async def scenario() -> Any:
        mine = await world(pg, 'mine', [Shot()])
        theirs = await world(pg, 'theirs', [Shot()])
        one = await edits.edit_capture_time(
            mine.project, theirs.keys, edits.TimeChange(shift_minutes=1)
        )
        many = await text.edit_text(mine.project, [*theirs.keys, 10**9], title='x')
        with mine.bound():
            async with async_session_factory()() as session:
                page = await view.read_media_metadata(session, mine.project, theirs.ids[0])
        return theirs, one, many, page

    theirs, one, many, page = asyncio.run(scenario())
    assert (one.status, one.missing) == ('missing', 1)
    assert (many.written, many.missing) == (0, 2)
    assert page is None
    assert _local(pg, theirs.keys[0]) == dt.datetime.fromisoformat('2019-06-14T18:22:05')


def _serial_world_shots() -> list[Shot]:
    return [Shot(serial='SN-004821'), Shot(serial='SN-000007'), Shot(serial='X-004821')]


def test_a_batch_shift_by_serial_suffix_writes_one_operation_and_a_dry_run_writes_nothing(
    pg,
) -> None:
    from src.schemas.curation.library_metadata import MediaFilter, MediaSelection
    from src.services.library.metadata import batch_edit

    async def scenario() -> Any:
        w = await world(pg, 'batch', _serial_world_shots())
        media = MediaSelection(filter=MediaFilter(serial_suffix='4821'))
        body = {'shift_minutes': 60}
        with w.bound():
            async with async_session_factory()() as session:
                dry = await batch_edit.run_media_edit(
                    session, w.project, 'capture_time', body, media, dry_run=True
                )
            untouched = [state(pg, k)['taken_local'] for k in w.keys]
            async with async_session_factory()() as session:
                done = await batch_edit.run_media_edit(
                    session, w.project, 'capture_time', body, media, dry_run=False
                )
        return w, dry, untouched, done

    w, dry, untouched, done = asyncio.run(scenario())
    assert (dry.dry_run, dry.n_media, dry.op_id) == (True, 2, None)
    assert {s.after['taken_local'] for s in dry.samples} == {'2019-06-14T19:22:05'}
    assert {s.before['taken_local'] for s in dry.samples} == {'2019-06-14T18:22:05'}
    assert len(set(untouched)) == 1
    assert (done.n_media, done.job_id) == (2, None)
    assert done.op_id is not None
    shifted = [state(pg, k)['taken_local'].isoformat() for k in w.keys]
    assert shifted == ['2019-06-14T19:22:05', '2019-06-14T18:22:05', '2019-06-14T19:22:05']


def test_a_job_that_is_run_again_continues_its_operation_and_writes_nothing_twice(pg) -> None:
    from src.services.library.metadata import batch_edit

    class Ctx:
        def __init__(self, resume: dict[str, str] | None) -> None:
            self.resume_from = resume
            self.job_id = None
            self.saved: dict[str, str] | None = None

        async def checkpoint(self, cursor: Any) -> None:
            self.saved = dict(cursor)

    async def scenario() -> Any:
        w = await world(pg, 'resume', [Shot(), Shot()])
        change = edits.TimeChange(shift_minutes=30)
        async with async_session_factory()() as session, project_tx(session, w.project):
            op = await human.open_operation(
                session,
                w.project,
                kind='capture_edit',
                created_by=human.LIBRARY_WRITER,
                params=change.params(),
            )
        ctx = cast('Any', Ctx({'op_id': str(op)}))
        with w.bound():

            async def write(op_id: uuid.UUID) -> edits.EditOutcome:
                return await edits.edit_capture_time(w.project, w.keys, change, op_id=op_id)

            first = await batch_edit.run_operation_job(
                ctx,
                w.project,
                'capture_edit',
                change.params(),
                write,
                2,
            )
            again = await batch_edit.run_operation_job(
                ctx,
                w.project,
                'capture_edit',
                change.params(),
                write,
                2,
            )
        return w, op, first, again

    w, op, first, again = asyncio.run(scenario())
    assert first['op_id'] == again['op_id'] == str(op)
    assert first['written'] == 2
    assert state(pg, w.keys[0])['taken_local'].isoformat() == '2019-06-14T18:52:05'
    assert state(pg, w.keys[0])['revision'] == 1
